# -*- coding: utf-8 -*-
"""用豆包 doubao-embedding-vision 接口生成词向量与句向量。

官方语义：
  - input 数组里的所有元素构成【一条样本】，返回【一个】向量；
  - 不支持一次请求返回多条独立向量，批量需客户端并发；
  - 响应结构为 {"data": {"embedding": [...]}}。

因此本脚本按“一条文本一个请求 + 线程池并发”实现，并支持：
  - 断点续跑（已完成的文本缓存在 cache 文件，重跑跳过）；
  - 失败重试与限流退避；
  - instructions 指令（官方要求聚类/STS 任务必须显式指定）；
  - 截断到 truncate_dim 后做 L2 归一化。

用法：
  set ARK_API_KEY=你的密钥
  python labels/gen_embedding_doubao.py --config configs/text_embedding_doubao.json
  python labels/gen_embedding_doubao.py --config configs/text_embedding_doubao.json --limit 200
"""
import argparse
import json
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pandas as pd
import torch
import torch.nn.functional as F


def read_table(path):
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if p.suffix.lower() == ".json":
        return pd.DataFrame(json.load(open(path, encoding="utf-8")))
    raise ValueError(f"Unsupported file type: {p.suffix}")


class DoubaoClient:
    def __init__(self, endpoint, model, api_key, dimensions=2048,
                 instructions="", timeout=60, retries=5):
        self.endpoint = endpoint
        self.model = model
        self.dimensions = dimensions
        self.instructions = instructions
        self.retries = retries
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.client = httpx.Client(timeout=timeout)

    def embed_one(self, text):
        payload = {
            "model": self.model,
            "encoding_format": "float",
            "input": [{"type": "text", "text": text}],
        }
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        if self.instructions:
            payload["instructions"] = self.instructions

        last = None
        for attempt in range(self.retries):
            try:
                res = self.client.post(self.endpoint, headers=self.headers, json=payload)
                if res.status_code == 429 or res.status_code >= 500:
                    raise RuntimeError(f"HTTP {res.status_code}: {res.text[:150]}")
                if res.status_code >= 400:
                    raise ValueError(f"HTTP {res.status_code}: {res.text[:300]}")
                data = res.json()["data"]
                vec = data["embedding"] if isinstance(data, dict) else data[0]["embedding"]
                return vec
            except (httpx.HTTPError, RuntimeError, KeyError, ValueError, TypeError) as e:
                last = e
                time.sleep(min(2 ** attempt, 20) + 0.2 * attempt)
        raise RuntimeError(f"重试 {self.retries} 次仍失败: {last}")

    def close(self):
        self.client.close()


def load_cache(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def save_cache(cache, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(cache, f, protocol=4)
    os.replace(tmp, path)


def encode_all(client, texts, cache_path, jobs=16, save_every=200):
    cache = load_cache(cache_path)
    todo = [t for t in dict.fromkeys(texts) if t and t not in cache]
    print(f"[INFO] 需要请求 {len(todo)} 条（已有缓存 {len(cache)} 条）")
    if not todo:
        return cache

    done = 0
    t0 = time.time()
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(client.embed_one, t): t for t in todo}
        for fut in as_completed(futures):
            text = futures[fut]
            try:
                vec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] 失败: {text[:20]} -> {e}")
                continue
            with lock:
                cache[text] = vec
                done += 1
                if done % save_every == 0:
                    save_cache(cache, cache_path)
                    speed = done / max(time.time() - t0, 1e-6)
                    print(f"[API] {done}/{len(todo)}  {speed:.1f} 条/s  ETA {(len(todo)-done)/max(speed,1e-6)/60:.1f} min")
    save_cache(cache, cache_path)
    print(f"[OK] 本次完成 {done} 条，用时 {(time.time()-t0)/60:.1f} min")
    return cache


def to_tensor(cache, texts, truncate_dim):
    vecs = [cache[t] for t in texts]
    emb = torch.tensor(vecs, dtype=torch.float32)
    if truncate_dim > 0 and emb.size(1) > truncate_dim:
        emb = emb[:, :truncate_dim]
    if emb.size(1) < truncate_dim:
        raise SystemExit(f"接口返回维度 {emb.size(1)} < truncate_dim {truncate_dim}")
    return F.normalize(emb, dim=-1)


def main():
    ap = argparse.ArgumentParser("Doubao embedding pipeline (per-text request + concurrency)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条，用于试跑")
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding="utf-8"))
    key = os.environ.get(cfg["model"].get("api_key_env", "ARK_API_KEY"), "")
    if not key:
        raise SystemExit("缺少密钥：请设置环境变量 ARK_API_KEY")

    rt = cfg.get("runtime", {})
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = str(out_dir / "embedding_cache.pkl")

    client = DoubaoClient(
        endpoint=cfg["model"]["endpoint"],
        model=cfg["model"]["model"],
        api_key=key,
        dimensions=int(rt.get("dimensions", 2048)),
        instructions=rt.get("instructions", ""),
        timeout=int(rt.get("timeout_sec", 60)),
        retries=int(rt.get("retries", 5)),
    )
    jobs = int(rt.get("jobs", 16))
    dims = int(rt.get("dimensions", 2048))
    truncate = int(rt.get("truncate_dim", 0) or 0)
    if truncate <= 0 or truncate > dims:
        # 默认跟随接口维度，不做客户端二次截断
        truncate = dims

    # 句子
    df = read_table(cfg["inputs"]["sentences_file"])
    col = cfg["inputs"].get("sentence_col", "sentence")
    sents = [s for s in df[col].dropna().astype(str).str.strip().tolist() if s]
    # 词
    tdf = read_table(cfg["inputs"]["tokens_file"])
    kcol = cfg["inputs"].get("token_key_col", "key")
    ecol = cfg["inputs"].get("token_explanation_col", "explanation")
    use_exp = bool(cfg["inputs"].get("use_expansion_text", True))
    concat_key = bool(cfg["inputs"].get("concat_key", True))
    key_to_text = {}
    for _, row in tdf.iterrows():
        k = row.get(kcol, "")
        if pd.isna(k) or not str(k).strip():
            continue
        k = str(k).strip()
        e = "" if pd.isna(row.get(ecol, "")) else str(row.get(ecol, "")).strip()
        if use_exp and e:
            # 拼接词本身，避免不同词共享同一句解释导致向量完全相同
            key_to_text[k] = f"{k}：{e}" if concat_key else e
        else:
            key_to_text[k] = k
    keys = list(key_to_text)
    texts = [key_to_text[k] for k in keys]

    if args.limit > 0:
        sents, keys, texts = sents[:args.limit], keys[:args.limit], texts[:args.limit]
        print(f"[INFO] --limit {args.limit}，只处理前 {args.limit} 条")

    print(f"[INFO] sentences={len(sents)} tokens={len(keys)} jobs={jobs}")
    cache = encode_all(client, sents + texts, cache_path, jobs=jobs)
    client.close()

    missing = [t for t in sents + texts if t not in cache]
    if missing:
        raise SystemExit(f"仍有 {len(missing)} 条未成功，例如：{missing[:3]}")

    sent_emb = to_tensor(cache, sents, truncate)
    word_emb = to_tensor(cache, texts, truncate)
    torch.save({"sentences": sents, "embeddings": sent_emb}, str(out_dir / "sentence_embeddings.pt"))
    torch.save({"keys": keys, "texts": texts, "embeddings": word_emb}, str(out_dir / "word_embeddings.pt"))
    print(f"[OK] word_embeddings.pt: {tuple(word_emb.shape)}")
    print(f"[OK] sentence_embeddings.pt: {tuple(sent_emb.shape)}")
    print(f"[OUT] {out_dir}")


if __name__ == "__main__":
    main()
