# Name That LLM

My solution for the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm): given a passage of 40 to 250 words, say which of 18 language models wrote it. The metric is balanced accuracy, and random guessing scores 0.056. The competition closes on 14 January 2027.

**Status:** the baseline and the first two encoders are done, more models are being trained. Nothing has been submitted yet.

## Results

| Model | Balanced accuracy, folds by prompt | Public leaderboard |
|---|---|---|
| Word TF-IDF, linear model | 0.322 | – |
| Character TF-IDF, linear model | 0.312 | – |
| Writing style only (punctuation, rhythm, small words) | 0.328 | – |
| Average of the three | 0.352 | – |
| ModernBERT-base, public pool only | 0.548 | – |
| ModernBERT-base, then fine-tuned on competition data | 0.558 | – |
| Average of the last two | 0.566 | – |
| DeBERTa-v3-base, average of the same two stages | 0.511 | – |
| ModernBERT and DeBERTa averaged | **0.578** | – |

Every experiment is logged in [experiments.csv](experiments.csv).

## How models are compared

- **Folds are split by prompt**, because the test prompts are new. With random folds the same word model drops from 0.322 to 0.122, so random folds are misleading here.
- **Test-like draws.** The hidden test seems to hold one or two passages per prompt, so scores are also measured on 300 random draws of that shape.
- **A change counts only if it is clearly better.** `compare()` resamples whole prompts and accepts a gain only when the low end of its 90% range is above zero.
- **Extra data is checked for leaks.** 26,637 rows of the public [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) cover the same topic as a training prompt. They are removed before training.

## Files

| Path | What it is |
|---|---|
| [NOTES.md](NOTES.md) | The problem, the rules, and what I have found |
| [PLAN.md](PLAN.md) | What I intend to try, and in what order |
| [validate.py](validate.py) | Folds and scoring shared by every experiment |
| [encoder.py](encoder.py) | Two-stage encoder training: public pool, then competition data |
| [qwen3_jax.py](qwen3_jax.py) | Qwen3 in plain JAX, for training larger LoRA classifiers on a TPU |
| [jobs/](jobs/) | One folder per run, with its settings and entry point |

## Notebooks on Kaggle

- [Classic baselines](https://www.kaggle.com/code/prayag1771/ntl-b01-classic-baselines)
- [Open Pool audit](https://www.kaggle.com/code/prayag1771/ntl-e01-pool-audit)
- [ModernBERT-base](https://www.kaggle.com/code/prayag1771/ntl-e03-modernbert-base)
- [DeBERTa-v3-base](https://www.kaggle.com/code/prayag1771/ntl-e04-deberta-v3-base)
- [ModernBERT-base, longer training](https://www.kaggle.com/code/prayag1771/ntl-e05-modernbert-paced)
- [Qwen3 in JAX, checked against the original](https://www.kaggle.com/code/prayag1771/ntl-t01-qwen3-jax-check)

## Running it

The simplest way is to open one of the notebooks above on Kaggle. To launch jobs from the command line, clone this repository into a folder next to `pipeline/` from [kaggle-competitions](https://github.com/prayag-1771/kaggle-competitions), then run:

```bash
python pipeline/runner.py step name-that-llm/jobs/b01-classic
```

Competition data is not included. Download it from Kaggle after accepting the rules.
