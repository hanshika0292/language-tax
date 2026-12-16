#!/usr/bin/env python3
"""Summarise block_tokens.csv: how many ten-sentence blocks fit inside each token limit."""
import csv, sys, statistics
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/block-fit")
LIMITS = [1024, 2048, 4096]
LANGS = ["eng_Latn", "hin_Deva", "mar_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "kan_Knda"]
rows = list(csv.DictReader(open(out / "block_tokens.csv")))
models = sorted({r["model"] for r in rows})
summary = []
for m in models:
    for l in LANGS:
        t = [int(r["tokens"]) for r in rows if r["model"] == m and r["lang"] == l and r["tokens"]]
        if not t:
            continue
        s = {"model": m, "lang": l, "blocks": len(t), "median_tokens": int(statistics.median(t)), "max_tokens": max(t)}
        for lim in LIMITS:
            s[f"fit_{lim}"] = sum(1 for x in t if x <= lim)
        summary.append(s)
cols = ["model", "lang", "blocks", "median_tokens", "max_tokens"] + [f"fit_{x}" for x in LIMITS]
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(summary)
with open(out / "summary.md", "w") as f:
    f.write("| Model | Language | Blocks | Median tokens per block | Largest block | Fit in 1,024 | Fit in 2,048 | Fit in 4,096 |\n|---|---|---|---|---|---|---|---|\n")
    for s in summary:
        f.write("| " + " | ".join(str(s[c]) for c in cols) + " |\n")
print(f"{len(summary)} model-language pairs summarised")
