# The Language Tax

What do Indian-language speakers lose when an AI model is made small enough to run on a budget phone?

This repository holds the first measurements and the code to repeat them. The goal is an open benchmark that
reports, for one language, one phone and one task, how often a small model returns a correct, usable answer.
**That benchmark does not exist yet.** What is here is a working prototype of the measurement kit, run on
laptops.

## Status (16 December 2026)

| | |
|---|---|
| Done | Token cost, text capacity and drift after compression, for three open models in seven languages. A test of English against Hindi calibration text |
| Not done | Tests on phones. Any judgement of answer quality. Review by native speakers |

## What is measured

Three things, kept separate:

1. **Token cost.** How many tokens the same sentence needs in each language.
2. **Text capacity.** How many ten-sentence passages fit inside a fixed token limit.
3. **Drift.** How far a compressed (quantized) model's next-token predictions move from the full-precision
   model's, as KL divergence measured with llama.cpp's `llama-perplexity`.

None of these is answer quality. They are cheap signals that may or may not predict whether a real answer is
correct. Testing that, with native speakers deciding what counts as correct, is the work ahead.

- **Models:** Llama 3.2 1B Instruct, Gemma 3 1B and Qwen3 1.7B, as full-precision GGUF files from the unsloth
  repositories, quantized with llama.cpp `llama-quantize` to Q8_0, Q4_K_M and Q3_K_M.
- **Text:** FLORES-200, which has the same sentences in every language. English, Hindi, Marathi, Bengali,
  Tamil, Telugu and Kannada.
- **Machines:** a 2017 Intel MacBook Pro (two cores, 8 GB, CPU only) and an Apple-silicon Mac.

## Results so far

### 1. The same sentence needs more tokens

Tokens for 997 parallel sentences, as a multiple of English:

| Model | English tokens per sentence | Hindi | Marathi | Bengali | Tamil | Telugu | Kannada |
|---|---|---|---|---|---|---|---|
| Gemma 3 1B | 27.0 | 1.3× | 1.4× | 1.2× | 1.5× | 1.8× | 1.9× |
| Llama 3.2 1B | 25.9 | 2.5× | 2.8× | 5.8× | 7.6× | 8.4× | 8.9× |
| Qwen3 1.7B | 26.3 | 4.5× | 4.6× | 5.0× | 6.1× | 7.0× | 6.9× |

This effect is well known and has been measured more widely by others (see Related work). It matters here as
an input to the next result. Source: `results/m5/tokens.csv`.

### 2. Two downloads of the same size hold very different amounts of text

990 parallel sentences grouped into 99 passages of ten sentences. Passages that fit inside 2,048 tokens:

| Language | Gemma 3 1B | Llama 3.2 1B | Qwen3 1.7B |
|---|---|---|---|
| English | 99 of 99 | 99 of 99 | 99 of 99 |
| Hindi | 99 of 99 | 99 of 99 | 99 of 99 |
| Marathi | 99 of 99 | 99 of 99 | 99 of 99 |
| Bengali | 99 of 99 | 98 of 99 | 99 of 99 |
| Tamil | 99 of 99 | 66 of 99 | 97 of 99 |
| Telugu | 99 of 99 | 37 of 99 | 80 of 99 |
| Kannada | 99 of 99 | 23 of 99 | 77 of 99 |

At 1,024 tokens the gap is wider, and at 4,096 tokens every passage fits in all three models. The Q4_K_M files
of Gemma 3 1B and Llama 3.2 1B are almost the same size (769 and 770 MiB). This is exact counting with each
model's own tokenizer. It measures capacity only, not comprehension. Source: `results/block-fit/`.

### 3. Drift after compression depends on the model and the language

Drift in each language divided by drift in English, at Q4_K_M, on the same 150 sentences. 1.00× means the
language moves as much as English does.

| Language | Gemma 3 1B | Llama 3.2 1B | Qwen3 1.7B |
|---|---|---|---|
| Hindi | 1.01× | 1.34× | 0.85× |
| Marathi | 1.98× | 1.56× | 1.17× |
| Bengali | 2.47× | 0.95× | 0.91× |
| Tamil | 1.36× | 0.76× | 0.97× |
| Telugu | 1.54× | 0.67× | 0.77× |
| Kannada | 3.34× | 0.96× | 0.78× |

Each figure has a standard error of roughly 4–8% of its value. Full table with errors, absolute values and
Q3_K_M: [`results/comparison.md`](results/comparison.md).

- Gemma 3 1B drifts far more in Kannada, Bengali and Marathi than in English, and no more in Hindi. After
  compression its top prediction is unchanged for 70% of Kannada tokens, against 87% in English.
- Llama 3.2 1B drifts more only in Hindi and Marathi. Qwen3 1.7B drifts about as much as in English.
- So there is no general rule that compression costs Indian languages more. It depends on the model and the
  language, and Hindi is a poor stand-in for the other five.
- The model that reads Indian scripts in the fewest tokens (Gemma) is the one that drifts most. The two that
  hold up per token need four to nine times as many tokens.

### 4. Calibration text in the matching language helps a little

Some quantization methods first run sample text through the model to see which weights matter most (in
llama.cpp, the importance matrix). That sample is the calibration text. Each model was quantized to Q4_K_M with
English calibration text and with Hindi calibration text: configured at the same token budget for both
(40 chunks of 512 tokens per sample), two separate samples of each, and scoring on the same 150 input
sentences as above. The original calibration logs are not in the repository, so actual consumption cannot be
checked from logs.

| Model | Drift in Hindi, Hindi text against English text | Drift in English, Hindi text against English text |
|---|---|---|
| Gemma 3 1B | 6.0% lower (± 2.8) | 2.7% higher (± 6.2) |
| Llama 3.2 1B | 6.0% lower (± 2.2) | 4.6% higher (± 1.6) |
| Qwen3 1.7B | 8.6% lower (± 2.7) | 6.3% higher (± 5.6) |

The ± is one standard error of the paired difference across chunks. Full table and checks:
[`results/calibration.md`](results/calibration.md).

- Hindi calibration text gave less drift in Hindi in all three models, and in all twelve pairings of a Hindi
  sample with an English sample. Each estimate is only about two to three standard errors from zero, so the
  direction is fairly safe and the size is rough.
- The cost to English looks somewhat smaller (3–6% more drift) and is clear only for Llama 3.2 1B.
- Using calibration text at all matters far more than its language. Against no calibration, either text cut
  drift in Hindi by 35–43% for Gemma and Qwen, and by 7–13% for Llama.
- For Qwen3 1.7B, English calibration text helped English much more than Hindi (52% against 35% less drift).
  Without calibration its Hindi drifted less than its English (0.85×). With English calibration text it drifted
  more (1.14×), and with Hindi text about the same (0.98×).

Only Hindi was tested, at one compression level.

## A correction

The first pass (15 December) scored the same number of tokens in every language. Because Indian-language text
needs more tokens, that covered about 630 English sentences but only about 70 Kannada ones on Llama 3.2 1B
(the token totals imply 633 and 71 sentence equivalents per 16,384 input tokens), so
languages were compared on different text. An AI-assisted review with a second AI tool caught this. The corrected pass selects the same
150 input sentences in every language, and every ratio fell: 36 of 36 matched comparisons, by 11.6% to 31.0%
(Q4_K_M and Q3_K_M; the 24 calibration rows are separate). Scoring still covers part of each 512-token chunk
and drops the last partial chunk, so exact scored coverage is not sentence-for-sentence identical.

Read the ratios next to the absolute numbers. In 22 of those 36 comparisons the absolute KL divergence in the
Indian language actually rose, and the English baseline rose by 17.45% to 35.30%. For example, at Q4_K_M on
Gemma 3 1B, Kannada KL went from 0.326436 to 0.329629 while English KL went from 0.072937 to 0.098686: the
Kannada-to-English ratio fell from 4.48× to 3.34× even though Kannada drift increased slightly. A ratio can
improve because the denominator got worse.

Both sets of numbers are kept: `results/intel/` (first pass), `results/intel-equal-content/` (corrected), and
[`results/comparison.md`](results/comparison.md) side by side.

The same review found a second flaw. The first test of whether Hindi calibration text helps Hindi gave Hindi
more calibration tokens than English: according to `results/preliminary-2026-12-15.md`, 71 against 54 for
Gemma (1.31×), 134 against 53 for Llama (2.53×) and 238 against 53 for Qwen (4.49×). It changed two things at
once. Those numbers are in `results/m5/` and should not be cited. The re-run was configured at an equal token
budget (40 chunks × 512 tokens per sample, two disjoint samples per language); the original calibration logs are
not in the repository, so actual consumption cannot be checked from logs. It found 6.0% to 8.6% less drift in
Hindi after Hindi calibration text against English text in all three models, but the twelve sample pairings
reuse the same samples. See result 4 above.

## Two more issues found in a second review (24 December 2026)

A second, AI-assisted review (ChatGPT) of this repository and of the proposal found two further defects in
the analysis scripts. Both were confirmed and are now fixed, with tests in `tests/`:

1. **Stale results.** `scripts/compare_passes.py` read the archived files `results/intel/summary.csv` and
   `results/intel-equal-content/summary.csv`, while the rerun scripts write `results/summary.csv` and
   `eq/results/summary.csv`. A fresh rerun could therefore regenerate the old comparison without any error.
   The script now requires both input paths explicitly, fails on a missing file, missing column, duplicate row
   or missing model/language/quantization row, and prints the selected paths, row counts and SHA-256 prefixes
   above the table and to the terminal.
2. **Silent truncation.** `scripts/calibration_test.py` paired the five calibration arms with `zip()` without
   checking that they had the same number of chunks. A synthetic test with a two-chunk arm beside three-chunk
   arms passed and reported three chunks. The script now requires chunk IDs to be unique and contiguous from
   1, requires all five arms of each model and evaluation language to have the same chunk ID set, and stops
   with an error (writing no output) if a log is missing or the IDs differ.

Neither fix changes the published numbers: the fixed scripts reproduce `results/comparison.md` (table body)
and `results/calibration.md` / `results/calibration_chunks.csv` byte for byte from the archived inputs and logs.
The original verification script can be run from a checkout as
`python3 verify_language_tax.py .`; the checks here are the project's own regression tests.

## Limits

- Drift is not answer quality. A model can drift and still answer correctly, or drift little and answer badly.
- The corrected pass uses 150 sentences because Indian-language text is slow to score on a two-core laptop.
  In English that is only 8 chunks, about 2,000 scored tokens, so the English baseline is the noisiest number
  here. The standard errors are computed over tokens and do not capture variation between passages.
- `llama-perplexity` scores the second half of each 512-token chunk and drops a last partial chunk. The passage
  is the same in every language, but the scored tokens do not line up sentence for sentence.
- The calibration test gives both languages the same number of tokens. Hindi needs more tokens per sentence, so
  the Hindi samples hold fewer sentences than the English ones (for Qwen3 1.7B, under a quarter as many). It
  cannot be equal in tokens and in sentences at once.
- One kind of text (translated news and encyclopaedia sentences), three models of 1–2 billion parameters,
  laptops and not phones.
- Ratios hide absolute size. Read them next to the absolute KL divergence in the result files.

## Run it yourself

Written for macOS with `git`, `curl` and the Xcode command line tools. About 25 GB of free disk. On Linux,
install CMake yourself and edit the CMake step in `scripts/intel_setup.sh`.

```bash
bash scripts/intel_setup.sh       # builds llama.cpp, downloads the three models and FLORES-200
bash scripts/run_kl.sh            # first pass: equal token count per language (about 8 hours on two cores)
bash scripts/intel_corrected.sh   # corrected pass: same sentences, then the calibration re-run (about 10 hours)
# compare_passes.py takes explicit paths. Archived inputs (the published table):
python3 scripts/compare_passes.py results/intel/summary.csv results/intel-equal-content/summary.csv
# After a fresh rerun, the outputs are results/summary.csv and eq/results/summary.csv:
python3 scripts/compare_passes.py results/summary.csv eq/results/summary.csv results/comparison-fresh.md
python3 scripts/calibration_test.py   # writes results/calibration.md and results/calibration_chunks.csv
python3 -m unittest discover -s tests -v  # checks the two analysis scripts
```

`scripts/block_fit.sh` and `scripts/m5_prelim.sh` expect a llama.cpp install that includes `llama-tokenize`
and `llama-imatrix` (for example Homebrew's). Settings are in `scripts/config.sh`.

## What is in here

| Path | What it is |
|---|---|
| `scripts/` | Everything needed to repeat the measurements |
| `results/comparison.md` | First pass and corrected pass, side by side |
| `results/intel-equal-content/` | Corrected pass: same 150 sentences in every language, 42 runs, plus the 24 calibration runs |
| `results/calibration.md` | English against Hindi calibration text, with per-chunk values in `calibration_chunks.csv` |
| `results/intel/` | First pass: equal token count per language, 63 runs |
| `results/block-fit/` | Token count of every ten-sentence passage, and how many fit each limit |
| `results/m5/` | Token counts, a replication on a second machine, and the confounded calibration test |
| `results/preliminary-2026-12-15.md` | The first write-up, with its known problems marked |

## Related work

Projects that already cover parts of this:

- [IndicLLMs](https://indicllms.com): open models in Indian languages on product tasks, with token overhead,
  speed and memory, measured on one computer. The closest existing project.
- Artificial Analysis with Liquid AI: capability, speed and memory of quantized models on flagship phones.
  Liquid AI's phone test harness, [Pipette](https://github.com/Liquid4All/pipette-clients), is open source.
- AI4Bharat's Indic LLM-Arena and Karya's Samiksha: human evaluation in Indian languages.
- "The Indic Token Tax in 2026", arXiv 2611.13058, on token cost.

Papers on compression and language:

- Marchisio et al. 2024, "How Does Quantization Affect Multilingual LLMs?", arXiv 2407.03211.
- Marie and Fujita 2025, "The Uneven Impact of Post-Training Quantization in Machine Translation", arXiv
  2508.20893.
- "Calibrating Beyond English", arXiv 2601.18306.
- Soualhi 2026, "The Multilingual Quantization Tax", arXiv 2608.09941.
- Thomas 2026, "Language-Conditional Dequantization", arXiv 2608.11786.

What this project aims to add is the join: affordable phones, native speakers deciding what counts as correct,
compression levels compared on the same task, and a test anyone can re-run.

## How this was built

The code was written with an AI coding assistant (Claude Code) at the maintainer's direction, and the analysis
was then reviewed with a second AI tool (ChatGPT), which found the two flaws described above. A further
AI-assisted review on 24 December 2026 found the two script defects described under "Two more issues found
in a second review". Every number in this README comes from the committed scripts and the CSV files in
`results/`.

## Licence

- Code: Apache-2.0, see [`LICENSE`](LICENSE).
- Results and text in this repository: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- FLORES-200 is CC BY-SA 4.0 and the models have their own licences. Neither is redistributed here; the
  scripts download them from their sources.

Corrections are welcome: please open an issue.
