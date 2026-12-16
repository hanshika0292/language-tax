#!/usr/bin/env python3
"""Collect the llama-perplexity logs into summary.csv and summary.md.

Drift vs English = mean KL divergence in that language / mean KL divergence in English, same model and
quantization. Drift is how far the quantized model's predictions move from the full-precision model's; it is
not a measure of answer quality. Standard library only.

Usage: summarize.py [LOG_DIR] [OUT_DIR]   (defaults: logs/ and results/)
"""
import csv, glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "logs")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results")
NUM = r"([-\d.]+)"


def grab(text, pat):
    m = re.search(pat, text)
    return float(m.group(1)) if m else None


rows = []
for path in sorted(glob.glob(os.path.join(LOGS, "kl.*.log"))):
    m = re.match(r"^kl\.(.+)\.([a-z]{3}_[A-Z][a-z]{3})\.(\w+)\.log$", os.path.basename(path))
    if not m:
        continue
    model, lang, quant = m.groups()
    text = open(path, encoding="utf-8", errors="replace").read()
    kld = grab(text, r"Mean\s+KLD:\s+" + NUM)
    if kld is None:
        continue
    rows.append({"model": model, "lang": lang, "quant": quant, "mean_kld": kld,
                 "kld_se": grab(text, r"Mean\s+KLD:\s+[-\d.]+\s+±\s+" + NUM),
                 "same_top_p": grab(text, r"Same top p:\s+" + NUM),
                 "ppl_ratio": grab(text, r"Mean PPL\(Q\)/PPL\(base\)\s*:\s+" + NUM)})

eng = {(r["model"], r["quant"]): r["mean_kld"] for r in rows if r["lang"] == "eng_Latn"}
for r in rows:
    e = eng.get((r["model"], r["quant"]))
    r["tax_vs_english"] = round(r["mean_kld"] / e, 2) if e else None

os.makedirs(OUT, exist_ok=True)
cols = ["model", "lang", "quant", "mean_kld", "kld_se", "same_top_p", "ppl_ratio", "tax_vs_english"]
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("| Model | Language | Quantization | Mean KL divergence | ± | Same top token % | PPL ratio | Drift vs English |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write("| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |\n")
print(f"{len(rows)} runs summarised")
