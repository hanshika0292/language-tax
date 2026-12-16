# Preliminary analysis · 15 Dec 2026

First measurements, run to check the problem statement before writing it down. Small and rough on purpose.

> **Read this with the correction.** Section 2 compares languages on an equal number of tokens, which is not
> the same text. The corrected pass on the same sentences is in [`comparison.md`](comparison.md) and gives
> ratios 12–31% lower. Section 3 is confounded and should not be cited. See "Known problems" below.

## Setup
- Models: Llama 3.2 1B Instruct, Gemma 3 1B, Qwen3 1.7B (full-precision GGUF from the unsloth repos), shrunk with
  llama.cpp `llama-quantize` to Q8_0, Q4_K_M and Q3_K_M. No reference text (importance matrix) unless stated.
- Text: FLORES-200 (CC BY-SA 4.0), the same sentences in every language. Measured on `dev` (997 sentences).
- Drift: `llama-perplexity --kl-divergence` against the full-precision model, 32 chunks of 512 tokens (16,384
  tokens per language). "Tax" = Hindi drift divided by English drift, same model and shrink level.
- Run twice: a 2017 Intel MacBook Pro (CPU, llama.cpp b13335, built from source) and an M5 Pro (Metal, Homebrew
  llama.cpp build 12774). Llama's Hindi tax matched: 1.64 / 1.64 / 1.71 and 1.63 / 1.64 / 1.71.
- Raw numbers: `results/m5/summary.csv`, `results/m5/tokens.csv`, `results/intel/summary.csv`. Scripts:
  `scripts/m5_prelim.sh`, `scripts/run_kl.sh`.

## 1. The same sentence needs far more tokens in Indian languages
Tokens per sentence, as a multiple of English (997 parallel sentences):

| Model | English tokens | Hindi | Marathi | Bengali | Tamil | Telugu | Kannada |
|---|---|---|---|---|---|---|---|
| Llama 3.2 1B | 25.9 | 2.5× | 2.8× | 5.8× | 7.6× | 8.4× | 8.9× |
| Gemma 3 1B | 27.0 | 1.3× | 1.4× | 1.2× | 1.5× | 1.8× | 1.9× |
| Qwen3 1.7B | 26.3 | 4.5× | 4.6× | 5.0× | 6.1× | 7.0× | 6.9× |

A phone produces tokens at a fixed rate, so the multiple is also how much longer the same sentence takes to
write, and how much less text fits in the model's memory.

## 2. Shrinking moves Hindi predictions more than English, in two of three models
Hindi drift divided by English drift, per token:

| Model | Q8_0 | Q4_K_M | Q3_K_M | Next token unchanged at Q4_K_M (English → Hindi) |
|---|---|---|---|---|
| Llama 3.2 1B | 1.6× | 1.6× | 1.7× | 89.4% → 86.5% |
| Gemma 3 1B | 1.8× | 1.4× | 1.6× | 88.3% → 82.0% |
| Qwen3 1.7B | 1.1× | 1.0× | 1.0× | 87.2% → 89.4% |

The ratio alone can mislead: read it with the absolute drift. For Gemma in Bengali the ratio is higher at Q8_0
(3.55×, drift 0.005) than at Q4_K_M (3.07×, drift 0.224), yet the Q4_K_M drift is about 43 times larger.

Token counts and drift are separate measurements. An earlier version of this note multiplied them into a
"per sentence" tax; that product is not a measure of answer quality and has been removed.

## 3. Does shrinking with Hindi reference text help Hindi?
Importance matrix built from FLORES `devtest` in English or in Hindi (never the text measured on).

| Model, level | Hindi drift: none | English reference | Hindi reference | Hindi reference vs English reference | Cost to English |
|---|---|---|---|---|---|
| Llama Q4_K_M | 0.061 | 0.056 | 0.053 | 5.7% lower | 3.2% higher |
| Llama Q3_K_M | 0.257 | 0.176 | 0.169 | 3.8% lower | 2.1% higher |
| Gemma Q4_K_M | 0.101 | 0.063 | 0.058 | 7.8% lower | 2.6% higher |
| Gemma Q3_K_M | 0.246 | 0.157 | 0.144 | 8.6% lower | 2.8% higher |
| Qwen Q4_K_M | 0.073 | 0.045 | 0.042 | 5.5% lower | 10.8% higher |
| Qwen Q3_K_M | 0.366 | 0.162 | 0.153 | 5.5% lower | 6.8% higher |

Any reference text helps a lot (Hindi drift falls 9–56%). Hindi reference text gave 4–9% less Hindi drift than
English reference text in six of six tests, **but this test changed two things at once**: the Hindi text is the
same sentences and so has many more tokens (calibration chunks, English vs Hindi: Llama 53 vs 134, Gemma 54 vs 71,
Qwen 53 vs 238). The gain could come from the language, the extra tokens, or both. To be re-run with equal token
budgets and several samples. Earlier work on this question: "Calibrating Beyond English" (arXiv 2601.18306). With English reference text the Hindi tax per token at Q4_K_M is 1.8× (Llama), 1.4× (Gemma) and
1.3× (Qwen); with Hindi reference text 1.6×, 1.2× and 1.1×.

## Known problems with this first pass (found in review, 16 Dec)
- **Equal tokens are not equal content.** Each run scores the first 16,384 tokens, which is about 630 English
  sentences but only 66–75 Tamil or Kannada sentences on Llama. Languages are compared on different text.
  **Re-run on 16 Dec** on the same 150 sentences in every language: see `comparison.md` and
  `intel-equal-content/`. The fixed-token results are kept in `intel/`.
- **Calibration test confounded** (section 3). **Re-run on 16 Dec** with equal token budgets and two samples: see
  `calibration.md`. Hindi calibration text gave 6–9% less drift in Hindi than English text, in all three models.
- **Ratios without absolute values** (section 2).

## What this does and doesn't show
- Drift is how far the shrunk model's predictions move from the full model's. It is not answer quality. Whether
  the answers get worse is what the native-speaker votes are for.
- 16,384 tokens per language, one kind of text (translated news and encyclopaedia sentences), three models of
  1–2B parameters, laptops, not phones.
- The token gap is a known and well-measured effect, including for Indian languages ("The Indic Token Tax in
  2026", arXiv 2611.13058; AIM Research's Indic Token Tax benchmark; IndicLLMs reports token overhead per model).
  The numbers here add nothing new on their own; they matter as an input to what fits and how long it takes on
  a phone.
- The standard error on each drift figure is about 1–2%, so the 4–9% in section 3 is small but consistent.

## What fits in a fixed input budget (added 16 Dec)
990 parallel sentences grouped into 99 blocks of ten; blocks that fit in 2,048 input tokens (Q4_K_M file sizes
in brackets). Counted by `scripts/block_fit.sh`; every block is in `block-fit/block_tokens.csv`.

| Language | Gemma 3 1B (769 MiB) | Llama 3.2 1B (770 MiB) | Qwen3 1.7B (1,056 MiB) |
|---|---|---|---|
| English, Hindi, Marathi | 99 | 99 | 99 |
| Bengali | 99 | 98 | 99 |
| Tamil | 99 | 66 | 97 |
| Telugu | 99 | 37 | 80 |
| Kannada | 99 | 23 | 77 |

At 4,096 tokens every block fits in all three. Two downloads of almost the same size differ fourfold in how much
Kannada text they can take in. This measures text capacity only, not comprehension or answer quality.

## Related projects (checked 16 Dec)
- IndicLLMs (indicllms.com): 19 open models, mostly Q4_K_M GGUF, six Indian-language settings, product tasks,
  token overhead, speed and memory, monthly updates. One computer, a model judge with hand checks, a private
  test set. The closest existing project.
- Artificial Analysis with Liquid AI: capability scores and on-phone speed and memory for quantized builds, on
  flagship phones. Liquid AI's phone test harness, Pipette, is open source (Apache-2.0).
- ML-QuantBench (Cis Labs): drift from full precision in 30 languages for 13 quantized builds of two ~27B models.
- AI4Bharat Indic LLM-Arena and Karya's Samiksha: human evaluation in Indian languages.

## Earlier work
- Marchisio et al. 2024, "How Does Quantization Affect Multilingual LLMs?", arXiv 2407.03211. Includes human
  evaluation (English, French, Japanese, Korean, Spanish), which found losses automatic scores understated.
- Marie and Fujita 2025, "The Uneven Impact of Post-Training Quantization in Machine Translation", arXiv
  2508.20893. Tests GGUF among four methods, across 55 languages including Indian ones.
- Soualhi 2026, "The Multilingual Quantization Tax", arXiv 2608.09941
- Thomas 2026, "Language-Conditional Dequantization", arXiv 2608.11786
