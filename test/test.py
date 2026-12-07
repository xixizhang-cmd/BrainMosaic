from pathlib import Path

import torch

# 用脚本位置推项目根，避免依赖工作目录（PyCharm 默认 cwd 是 test/）
ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "datasets" / "Chisco"

GROUPS = [("B (1024+instr)", "text_assets_doubao_instr1024"),
          ("C (1024 no-instr)", "text_assets_doubao_noinstr")]

for name, d in GROUPS:
    W = torch.load(ASSETS / d / "word_embeddings.pt", weights_only=False)
    m = dict(zip(W["keys"], W["embeddings"]))
    print(f"\n===== {name} =====")
    for q in ["苹果", "吃饭", "酒店", "老师", "手机", "便宜"]:
        if q not in m:
            continue
        sim = W["embeddings"] @ m[q]
        top = torch.topk(sim, 7).indices.tolist()
        print(f"  {q}: " + "、".join(f"{W['keys'][i]}({float(sim[i]):.2f})" for i in top[1:6]))
