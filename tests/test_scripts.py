#!/usr/bin/env python3
"""Regression checks for the two analysis scripts.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
FIRST = ROOT / "results" / "intel" / "summary.csv"
CORRECTED = ROOT / "results" / "intel-equal-content" / "summary.csv"
MODELS = ["gemma-3-1b", "llama-3.2-1b", "qwen3-1.7b"]
EVAL_LANGS = ["hin_Deva", "eng_Latn"]
TAGS = ["Q4_K_M", "Q4_K_M_iENa", "Q4_K_M_iENb", "Q4_K_M_iHIa", "Q4_K_M_iHIb"]


def run(script, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                           cwd=ROOT, capture_output=True, text=True)


def log_line(k, value):
    # Same columns as llama-perplexity's per-chunk table; the third number (value) is the running mean KL.
    return (f"   {k}      38.9723 ±    8.9595       0.06751 ±    0.03659       "
            f"{value:.5f} ±    0.01031     7.239 ±  1.386 %    84.314 ±  2.282 %\n")


def write_logs(folder, chunks=None, values=None):
    """Write one log for every model/eval language/tag; chunks maps (model, lang, tag) -> id list."""
    folder.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        for lang in EVAL_LANGS:
            for tag in TAGS:
                ids = (chunks or {}).get((m, lang, tag), [1, 2, 3])
                value = (values or {}).get((m, lang, tag), 0.10)
                with open(folder / f"kl.{m}.{lang}.{tag}.log", "w") as f:
                    f.write("chunk  PPL  ln(PPL(Q)/PPL(base))  KL Divergence  Δp RMS  Same top p\n")
                    for k in ids:
                        f.write(log_line(k, value))


def rewrite_csv(path, fn):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys())
    rows = fn(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class ComparePassesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_explicit_inputs_change_the_output(self):
        first, corrected = self.tmp / "first.csv", self.tmp / "corrected.csv"
        shutil.copyfile(FIRST, first)
        shutil.copyfile(CORRECTED, corrected)
        out1, out2 = self.tmp / "out1.md", self.tmp / "out2.md"
        r = run("compare_passes.py", first, corrected, out1)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        text1 = out1.read_text()
        self.assertIn("4.48×", text1)
        self.assertIn("3.34×", text1)
        self.assertIn(str(first), text1)
        self.assertIn("sha256", text1)

        def double_gemma_kannada(rows):
            for row in rows:
                if row["model"] == "gemma-3-1b" and row["lang"] == "kan_Knda" and row["quant"] == "Q4_K_M":
                    row["mean_kld"] = str(float(row["mean_kld"]) * 2)
            return rows

        rewrite_csv(corrected, double_gemma_kannada)
        r = run("compare_passes.py", first, corrected, out2)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        text2 = out2.read_text()
        self.assertNotEqual(text1, text2)
        self.assertIn("6.68×", text2)

    def test_missing_file_fails_and_writes_nothing(self):
        out = self.tmp / "out.md"
        r = run("compare_passes.py", FIRST, self.tmp / "missing.csv", out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not found", r.stderr + r.stdout)
        self.assertFalse(out.exists())

    def test_missing_row_fails(self):
        first, corrected = self.tmp / "first.csv", self.tmp / "corrected.csv"
        shutil.copyfile(FIRST, first)
        shutil.copyfile(CORRECTED, corrected)
        rewrite_csv(corrected, lambda rows: [r for r in rows
                                              if not (r["model"] == "gemma-3-1b" and r["lang"] == "kan_Knda"
                                                      and r["quant"] == "Q4_K_M")])
        out = self.tmp / "out.md"
        r = run("compare_passes.py", first, corrected, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing row", r.stderr + r.stdout)
        self.assertFalse(out.exists())


class CalibrationTestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.logs, self.out = self.tmp / "logs", self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_equal_chunks_pass_and_change_with_values(self):
        write_logs(self.logs, values={("gemma-3-1b", "hin_Deva", "Q4_K_M_iHIa"): 0.05})
        r = run("calibration_test.py", self.logs, self.out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        with open(self.out / "calibration_chunks.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(MODELS) * len(EVAL_LANGS) * len(TAGS) * 3)
        self.assertIn("| Gemma 3 1B | Hindi | 3 |", r.stdout)

        write_logs(self.logs, values={("gemma-3-1b", "hin_Deva", "Q4_K_M_iHIa"): 0.01})
        r2 = run("calibration_test.py", self.logs, self.out)
        self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
        self.assertNotEqual(r.stdout, r2.stdout)

    def test_unequal_chunk_counts_fail(self):
        write_logs(self.logs, chunks={("gemma-3-1b", "hin_Deva", "Q4_K_M_iHIa"): [1, 2]})
        r = run("calibration_test.py", self.logs, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("chunk IDs differ between calibration arms", r.stderr + r.stdout)
        self.assertFalse(self.out.exists())

    def test_non_contiguous_ids_fail(self):
        write_logs(self.logs, chunks={("llama-3.2-1b", "eng_Latn", "Q4_K_M"): [1, 3, 4]})
        r = run("calibration_test.py", self.logs, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not contiguous from 1", r.stderr + r.stdout)
        self.assertFalse(self.out.exists())

    def test_duplicate_ids_fail(self):
        write_logs(self.logs, chunks={("qwen3-1.7b", "hin_Deva", "Q4_K_M_iENa"): [1, 1, 3]})
        r = run("calibration_test.py", self.logs, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("duplicate chunk IDs", r.stderr + r.stdout)
        self.assertFalse(self.out.exists())

    def test_missing_log_fails(self):
        write_logs(self.logs)
        os.remove(self.logs / "kl.gemma-3-1b.hin_Deva.Q4_K_M.log")
        r = run("calibration_test.py", self.logs, self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing log", r.stderr + r.stdout)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
