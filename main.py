# main.py —— BrainMosaic-SID 的训练/评估入口
#
# 整体流程：
#   读配置 → 存档参数 → 设随机种子 → 词库维度对齐
#   → 建数据集 → 建模型 → 建优化器 → 建 DataLoader
#   → [可选] 加载权重 → [可选] 仅评估并退出
#   → 循环 epochs 轮：训练 → 学习率步进 → 验证 → 记录最优
#   → 全部轮次结束后写出 epoch_history.json / best_summary.json
import json
import os
import random
import shlex
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

import util.misc as utils
from config_args import apply_recommended_transformer_dims, parse_args


def save_run_config(args):
    """把本次运行的全部超参加上命令行、时间戳写入 output_dir/args.json。

    用途：事后回溯“这一版结果是用什么配置跑出来的”。
    """

    def _to_jsonable(v):
        # Path 对象无法直接 JSON 化，先转字符串
        if isinstance(v, Path):
            return str(v)
        try:
            json.dumps(v)
            return v
        except Exception:
            # 其它不可序列化类型（如自定义对象）统一降级为字符串，避免存档失败
            return str(v)

    cfg = {k: _to_jsonable(v) for k, v in vars(args).items()}
    cfg["_cmd"] = " ".join(shlex.quote(s) for s in sys.argv)   # 完整命令行，便于复现
    cfg["_time"] = datetime.now().isoformat(timespec="seconds")  # 本次启动时间

    out_path = Path(args.output_dir) / "args.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def build_dataloaders(args, dataset_train, dataset_val):
    """构造训练/验证两个 DataLoader。

    训练集：随机采样 + drop_last（保证批内形状一致，便于堆叠 EEG 张量）
    验证集：顺序采样 + 不丢最后不满批（保证 1252 条全部被评估）
    两者都用 utils.collate_fn，因为标签（词列表、簇向量）是变长的，
    只能打包成 list[dict]，不能堆成单个张量。
    """
    if args.distributed:
        # 多卡：每个进程取数据的一个分片
        sampler_train = DistributedSampler(dataset_train)
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True
    )
    data_loader_train = DataLoader(
        dataset_train,
        batch_sampler=batch_sampler_train,
        collate_fn=utils.collate_fn,
        num_workers=args.num_workers,   # Windows 下过大易卡在 spawn，必要时设 0
    )
    data_loader_val = DataLoader(
        dataset_val,
        batch_size=args.batch_size,
        sampler=sampler_val,
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=args.num_workers,
    )
    return sampler_train, data_loader_train, data_loader_val


def main():
    args = parse_args()   # 命令行参数覆盖配置文件同名字段

    # 延迟导入：避免 config_args 与 datasets/models 之间的循环导入
    from datasets import build_dataset, load_token_bank
    from engine import evaluate, train_one_epoch
    from models import build_model

    # 初始化分布式环境；单机时会打印 "Not using distributed mode"
    utils.init_distributed_mode(args)

    if not args.output_dir:
        # 未指定输出目录时按时间戳建一个，避免多次运行互相覆盖
        args.output_dir = f"outputs/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(args.output_dir, exist_ok=True)

    if utils.is_main_process():
        save_run_config(args)   # 只有主进程存档，避免多卡重复写
        print(args)             # 日志里那一整行 Namespace(...) 就是这里打印的

    device = torch.device(args.device)
    # 加 rank 让各卡的随机流不同；单卡时即固定 seed，保证可复现
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # 以 token bank 的实际维度为准，自动对齐 hidden_dim
    # 目的：省去“嵌入 truncate_dim / 聚类 truncate_dim / 训练 hidden_dim 三处必须一致”的手工约束
    bank_pt = os.path.join(args.token_path, "embeddings.pt")
    if os.path.exists(bank_pt):
        bank_dim = int(torch.load(bank_pt, map_location="cpu")["embeddings"].size(1))
        if bank_dim != args.hidden_dim:
            print(f"[WARN] token bank 维度={bank_dim}，配置 hidden_dim={args.hidden_dim}，"
                  f"自动对齐为 {bank_dim}（并重算 nheads / dim_feedforward）")
            args.hidden_dim = bank_dim
            args.nheads = None            # 置空以便重新按推荐映射推导
            args.dim_feedforward = None
            args = apply_recommended_transformer_dims(args)

    # 载入词库（簇中心矩阵 + 词→簇映射 + 簇成员表），并按需 L2 归一化
    token_bank = load_token_bank(
        args.token_path,
        dim=args.hidden_dim,
        normalize=bool(args.normalize_token_emb),
    )
    # 建数据集阶段会做样本过滤：句子不在句向量表中、或分词后无一命中词库的样本被丢弃，
    # 因此实际样本数可能小于 train.pt / val.pt 里的条数
    dataset_train = build_dataset(split="train", args=args, token_bank=token_bank)
    dataset_val = build_dataset(split="val", args=args, token_bank=token_bank)

    # 一次性返回：模型(DETR) + 损失模块(含匈牙利匹配器) + 后处理器(含阈值与检索)
    model, criterion, postprocessors = build_model(args, token_bank)
    model.to(device)

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module   # 存/取权重时用未包装的原始模型

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if utils.is_main_process():
        print(f"Number of parameters: {n_parameters}")

    # 参数分两组，学习率不同（DETR 惯例：主干易学崩，给小学习率）
    # 注意判据是参数名里是否含 "backbone"
    param_dicts = [
        {
            "params": [
                p
                for n, p in model_without_ddp.named_parameters()
                if "backbone" not in n and p.requires_grad
            ]
        },
        {
            "params": [
                p
                for n, p in model_without_ddp.named_parameters()
                if "backbone" in n and p.requires_grad
            ],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)  # 第 lr_drop 轮 ×0.1

    sampler_train, data_loader_train, data_loader_val = build_dataloaders(
        args, dataset_train, dataset_val
    )

    if args.resume:
        # 加载权重做“热启动”。engine 保存的 ckpt 只含 model 与元信息，
        # 没有 optimizer/lr_scheduler/epoch，因此不会恢复训练状态（不是断点续训）
        checkpoint = torch.load(args.resume, map_location="cpu")
        model_without_ddp.load_state_dict(checkpoint["model"])
        if all(k in checkpoint for k in ("optimizer", "lr_scheduler", "epoch")):
            optimizer.load_state_dict(checkpoint["optimizer"])
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            args.start_epoch = checkpoint["epoch"] + 1

    if args.eval:
        # 只评估不训练，结果写到 output_dir/eval_only，与训练期的 eval_embeddings 分开
        eval_out = evaluate(
            model=model,
            criterion=criterion,
            postprocessors=postprocessors,
            data_loader=data_loader_val,
            device=device,
            epoch=None,
            save_dir=os.path.join(args.output_dir, "eval_only"),
        )
        stats = eval_out["stats"]
        if utils.is_main_process():
            print(f"Eval matching_acc={stats.get('matching_accuracy', 0.0):.4f}")
            print(f"Eval mean_cos={stats.get('mean_cosine', 0.0):.4f}")
        return

    if utils.is_main_process():
        print("Start training")

    best_acc = None        # 历史最优 matching_accuracy（由 engine.evaluate 内部比较）
    best_ckpt_path = None
    best_epoch = None
    epoch_history = []     # 每轮的 train/val 统计；注意只在循环结束后才写盘

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            # 每个 epoch 换一次采样顺序的种子，否则各卡每轮拿到相同分片
            sampler_train.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch, args.clip_max_norm
        )
        lr_scheduler.step()

        eval_out = evaluate(
            model=model,
            criterion=criterion,
            postprocessors=postprocessors,
            data_loader=data_loader_val,
            device=device,
            epoch=epoch,
            best_acc=best_acc,
            best_ckpt_path=best_ckpt_path,
            save_dir=os.path.join(args.output_dir, "eval_embeddings"),
        )
        stats = eval_out["stats"]

        if eval_out.get("best_updated"):
            # 本轮验证刷新了最优，engine 内部已保存 .pth 与 .topk.json
            best_acc = float(stats.get("matching_accuracy", 0.0))
            best_ckpt_path = eval_out["best_ckpt_path"]
            best_epoch = eval_out.get("best_epoch", epoch)

        if utils.is_main_process():
            epoch_record = {
                "epoch": epoch,
                "train": {k: float(v) for k, v in train_stats.items()},
                "val": {k: float(v) for k, v in stats.items()},
            }
            epoch_history.append(epoch_record)
            print(
                f"[Epoch {epoch}] "
                f"train_loss={train_stats.get('loss', 0.0):.4f} "
                f"val_loss={stats.get('loss', 0.0):.4f} "
                f"matching_acc={stats.get('matching_accuracy', 0.0):.4f} "
                f"mean_cos={stats.get('mean_cosine', 0.0):.4f}"
            )

    if utils.is_main_process():
        # 全部轮次跑完才落盘：中途 Ctrl+C 时这两个文件不会存在
        with open(os.path.join(args.output_dir, "epoch_history.json"), "w", encoding="utf-8") as f:
            json.dump(epoch_history, f, ensure_ascii=False, indent=2)
        with open(os.path.join(args.output_dir, "best_summary.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_epoch": best_epoch,
                    "best_acc": best_acc,
                    "best_ckpt_path": best_ckpt_path,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )


if __name__ == "__main__":
    # Windows 多进程 DataLoader 必须有此保护，否则 spawn 会递归执行主脚本
    main()
