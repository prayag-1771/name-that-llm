# Name That LLM

My solution for the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm): given a passage of 40 to 250 words, say which of 18 language models wrote it. The metric is balanced accuracy, and random guessing scores 0.056. The competition closes on 14 January 2027.

**Status (29 December 2026):** my best submission scores 0.766 on the public leaderboard. It is the newest public pipeline (0.780 for its author) with my own Qwen3-4B reader and my imitator; the unchanged copy scored 0.764. The likely reasons: it ran out of time, and on a slow machine it loads its largest models too slowly. Versions with a time limit for the slowest step and with faster loading come next. The next notebooks have my new Phi-4 reader and a new check by the big open model Kimi-K3, together and one by one.

What I know so far:
- My reader adds about 0.006 to strong public systems on passages that none of them has seen, my imitator 0.003 to 0.005, both together 0.007. Eight training recipes for the reader came out about equal.
- What the reader adds comes from the other answers to the same prompt that it sees next to a passage. The hidden test does not say which answers belong together. My way of finding them gets the whole group right for 87 to 95% of the passages, the way of the best public notebooks for 65 to 86%.
- Two thirds of the remaining mistakes are mix-ups between models of the same company.
- My first large reader, Phi-4 trained on a TPU, is right on 0.70 of the passages when it sees four answers to a prompt. It adds 0.011 (90% range 0.005 to 0.017) to a strong system on prompts that none of its parts has seen. Three more are waiting for a free TPU.

The first submission, a simple baseline of word counts, scored 0.342. My own test had said 0.352, so the two agree.

## Results

| Model | Balanced accuracy, folds by prompt | Public leaderboard |
|---|---|---|
| Word TF-IDF, linear model | 0.322 | – |
| Character TF-IDF, linear model | 0.312 | – |
| Writing style only (punctuation, rhythm, small words) | 0.328 | – |
| Average of the three | 0.352 | 0.342 |
| Letter and word statistics of every author, from the public pool | 0.418 | – |
| ModernBERT-base, public pool only | 0.548 | – |
| ModernBERT-base, then fine-tuned on competition data | 0.558 | – |
| Average of the last two | 0.566 | – |
| DeBERTa-v3-base, average of the same two stages | 0.511 | – |
| ModernBERT-base, trained longer on more pool data | 0.550 | – |
| ModernBERT and DeBERTa averaged | 0.578 | – |
| All three encoders averaged | 0.590 | – |
| Qwen3-4B imitator, public pool only | 0.566 | – |
| Qwen3-4B imitator, then fine-tuned on competition data | 0.587 | – |
| Qwen3-8B reader, public pool only | 0.641 | – |
| Qwen3-8B reader, then fine-tuned on competition data | 0.667 | – |
| Qwen3-4B reader, public pool only | 0.651 | – |
| Qwen3-4B reader, then fine-tuned on competition data | 0.670 | – |
| Phi-4 reader, public pool only | 0.679 | – |
| Phi-4 reader, then fine-tuned on competition data | **0.699** | – |
| Public pipeline by siemmebrahtu, unchanged copy (`s01`) | – | 0.761 |
| The same pipeline with my reader, imitator and prompt groups (`s02`) | – | 0.765 |
| `s02` with equal weights for the four large readers and quicker copies (`s03`) | – | 0.756 |
| `s03` with fast copies of all inputs (`s04`) | – | 0.711 |
| Public pipeline by goodpjw2008 (0.780), unchanged copy (`s07`) | – | 0.764 |
| The same with my 4B reader and imitator (`s08`) | – | **0.766** |

The longer ModernBERT run scored lower than the short one, so more data no longer helps a model of this size. It still adds a little to the average. The Qwen3-4B reader has reached that point too: a second training session brought it from 0.651 to 0.654 before fine-tuning, and it stayed at 0.670 after it.

Every experiment is logged in [experiments.csv](experiments.csv).

## Reading answers side by side

[reader.py](reader.py) trains a language model that sees one to four answers to the same prompt at once and names the author of each. Each model trained for one session of about 10 hours on two T4 GPUs:

| Model | Passages read | Each answer alone | In pairs | In fours |
|---|---|---|---|---|
| Qwen3-4B | 345,000 | 0.619 | 0.653 | 0.678 |
| Qwen3-8B | 190,000 | 0.617 | 0.645 | 0.671 |

In the same time the smaller model reads almost twice as much, and that is worth more than its size. Both were still improving at the end: every doubling of the passages read added about 0.04 on held-out prompts. The scores in the table above are averages of the three ways of reading.

These scores group the answers by their known prompt. The hidden test does not say which passages share a prompt, so there the groups have to be guessed from the text and the gain will be smaller.

## What a model adds to a strong public system

A model can score well alone and still add nothing to a strong ensemble. stupidxie's team published the [out-of-fold predictions](https://www.kaggle.com/datasets/stupidxie/ntl-e11b-audit-oofs) of their full system, which scored 0.771 on the public leaderboard. [stack.py](stack.py) mixes my own out-of-fold predictions into theirs on the same 60 test-like draws.

| Added to the public system (0.811 on these draws) | Best result | Proven gain? |
|---|---|---|
| My three encoders averaged | 0.811 | no |
| Letter and word statistics | 0.812 | no |
| My Qwen3-8B reader | 0.813 | yes, +0.002 (90% range 0.001 to 0.003) |
| My Qwen3-4B reader, before and after fine-tuning averaged | **0.817** | yes, +0.006 (90% range 0.004 to 0.009) |
| Published models that imitate the Claude, Gemini and GPT models, by [yurimizuki99](https://www.kaggle.com/datasets/yurimizuki99/ntl-claude-classlm-4b) and [sanpier](https://www.kaggle.com/datasets/sanpier/ntl-classlm-gpt4) | 0.813 | yes, +0.002, but too little to be worth the time |
| My own small imitator, Qwen3-1.7B after 45 minutes on one GPU. It learns how all 18 models would continue a text | 0.815 to 0.816 | yes, +0.003 and +0.005 (trained twice) |
| The same, but it reads the other answers to the prompt first | 0.816 | yes, +0.006, but most of it is known to my reader already |
| The same design with Qwen3-4B, a full session on two GPUs | 0.816 | yes, +0.005, no more than the small one |
| Seven published readers by [siddhantrajhans](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code), one at a time | 0.810 to 0.814 | only the best one, a two-stage 27B reader |

Two thirds of that system's errors are between models of the same family, mostly Gemini 3.7 and 3.8 Flash, and the three GPT-5.6 models. The public pool is weakest for the same Gemini pair. [NOTES.md](NOTES.md) lists which sources teach these differences well. Correcting for sources that hold only one of two sibling models does not help: over 33 pairs it makes a simple judge slightly worse. Replacing the pool's own passage weights does not help either.

That published system is older than the best public notebooks of today. Their core is four large readers (Phi-4, Qwen3-14B, Mistral-24B, Gemma-4 31B) by stupidxie's team, and for those I use a second test: 2,428 [public passages](https://www.kaggle.com/datasets/aryanawasthiteykik/ntl-frozen-features) by 12 of the 18 models that neither they nor my reader have seen. The four together are right for 82.9% of them, always choosing among the 12.

| Added to the four large readers, with 25% of the vote | Result | 90% range of the gain |
|---|---|---|
| **My Qwen3-4B reader before fine-tuning, reads groups of answers** | **0.837** | +0.001 to +0.015 |
| The same reader, every passage alone | 0.829 | -0.006 to +0.007 |
| My reader after fine-tuning on the competition data | 0.827 | -0.009 to +0.006 |

## How models are compared

- **Folds are split by prompt**, because the test prompts are new. With random folds the same word model drops from 0.322 to 0.122, so random folds are misleading here.
- **Test-like draws.** The hidden test seems to hold only a few passages per prompt, so scores are also measured on 300 random draws of that shape.
- **A change counts only if it is clearly better.** `compare()` resamples whole prompts and accepts a gain only when the low end of its 90% range is above zero.
- **Extra data is checked for leaks.** 26,637 rows of the public [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) cover the same topic as a training prompt. They are removed before training. Another 22,062 passages from newer public sets pass the same check and can be added; almost all of them come with a rival's answer to the same prompt.

## Files

| Path | What it is |
|---|---|
| [NOTES.md](NOTES.md) | The problem, the rules, and what I have found |
| [PLAN.md](PLAN.md) | What I intend to try, and in what order |
| [validate.py](validate.py) | Folds and scoring shared by every experiment |
| [encoder.py](encoder.py) | Two-stage encoder training: public pool, then competition data |
| [groups.py](groups.py) | Builds the groups of answers to one prompt, for training and scoring |
| [reader.py](reader.py) | Trains a Qwen3 reader on two GPUs, with pacing and checkpoints; can go on from an earlier run's weights |
| [reader_jax.py](reader_jax.py) | The same reader for a TPU; all chips work on every step |
| [imitator.py](imitator.py) | Language models that learn to write like every author, and ask under whose name a passage is most likely |
| [imitator_jax.py](imitator_jax.py) | The one-read imitator for a TPU |
| [imitation.py](imitation.py) | Trains the one-read imitator on GPUs or a TPU: public pool, then competition data, once per fold |
| [gpu.py](gpu.py), [tpu.py](tpu.py) | Training loops for several GPUs and for all chips of a TPU, with pacing and checkpoints |
| [grouping.py](grouping.py) | Guesses which test passages share a prompt, by one similarity and a cut-off |
| [pairs.py](pairs.py) | The same with a small model that judges pairs of passages, and the rule that the answers to one prompt all have different authors |
| [split.py](split.py) | Runs one large frozen model on two GPUs as a pipeline |
| [regroup.py](regroup.py) | Finds the answers to one prompt inside a submission notebook |
| [near.py](near.py) | Copies the model files of the next stages to the local disk while the GPUs are busy |
| [checkup.py](checkup.py) | Finds out which step of a scored run failed, although Kaggle shows no log of it |
| [fast_inputs.py](fast_inputs.py) | Reads the large input files from Kaggle models instead of datasets, which can be 200 times slower |
| [predict.py](predict.py) | Runs trained readers and imitators on new passages, offline |
| [quick_read.py](quick_read.py) | Loads large models up to 14 times faster on Kaggle, by reading their files with 32 readers shortly before they are needed |
| [packed.py](packed.py) | Runs large models trained on a TPU on GPUs, with the frozen weights in 8 bits |
| [stack.py](stack.py) | Measures what a model adds to a strong public system: mixed over all 18 models, and only between models of one company |
| [hostlike.py](hostlike.py) | Tests whether a public dataset sounds like the competition's own passages |
| [qwen3_jax.py](qwen3_jax.py) | Qwen3, Qwen2.5, Mistral, Llama, Phi-4 and Seed-OSS in plain JAX, for training larger LoRA classifiers on a TPU |
| [build_submission.py](build_submission.py) | Builds a submission notebook from a public one plus my own readers and imitators |
| [own_stage.py](own_stage.py) | The stage of that notebook that runs my models. If one fails or takes too long, the public blend stays as it was |
| [submissions/](submissions/) | One settings file per submission notebook |
| [jobs/](jobs/) | One folder per run, with its settings and entry point |
| [queue.json](queue.json) | The runs that come next, in order, started one after another as machines become free |

## Notebooks on Kaggle

- [All shared code](https://www.kaggle.com/code/prayag1771/ntl-code)
- [Classic baselines](https://www.kaggle.com/code/prayag1771/ntl-b01-classic-baselines)
- [Open Pool audit](https://www.kaggle.com/code/prayag1771/ntl-e01-pool-audit)
- [ModernBERT-base](https://www.kaggle.com/code/prayag1771/ntl-e03-modernbert-base)
- [DeBERTa-v3-base](https://www.kaggle.com/code/prayag1771/ntl-e04-deberta-v3-base)
- [ModernBERT-base, longer training](https://www.kaggle.com/code/prayag1771/ntl-e05-modernbert-paced)
- [Qwen3 and its relatives in JAX, checked against the originals](https://www.kaggle.com/code/prayag1771/ntl-t01-qwen3-jax-check)
- [GPU and TPU readers checked against each other](https://www.kaggle.com/code/prayag1771/ntl-t02-reader-jax-check)
- [Rehearsal of the TPU training on eight simulated chips](https://www.kaggle.com/code/prayag1771/ntl-t03-tpu-rehearsal)
- [Imitator for a TPU, checked against the GPU version](https://www.kaggle.com/code/prayag1771/ntl-t04-imitator-jax-check)
- [What makes a LoRA reader train faster on a T4?](https://www.kaggle.com/code/prayag1771/ntl-t05-gpu-speed) (less recomputing and a fused norm: 1.3 times)
- [Compiled layers in a real training](https://www.kaggle.com/code/prayag1771/ntl-t06-compiled-layers) (another tenth faster, same result)
- [Qwen3-4B reader](https://www.kaggle.com/code/prayag1771/ntl-r01-reader-qwen3-4b)
- [Qwen3-4B reader, trained for a second session](https://www.kaggle.com/code/prayag1771/ntl-r08-reader-qwen3-4b-more) (hardly better: more of the same training no longer helps)
- [Qwen3-8B reader](https://www.kaggle.com/code/prayag1771/ntl-r02-reader-qwen3-8b)
- [Which test passages share a prompt?](https://www.kaggle.com/code/prayag1771/ntl-c01-grouping) (stopped at its time limit, half done)
- [Do texts about the same topic help?](https://www.kaggle.com/code/prayag1771/ntl-c02-topic-match) (no)
- [Does the public pool cover the hidden test's topics?](https://www.kaggle.com/code/prayag1771/ntl-c03-topic-coverage)
- [Do readers do better on topics they met in training?](https://www.kaggle.com/code/prayag1771/ntl-c04-topic-memory)
- [Which pool sources can be trusted for sibling models?](https://www.kaggle.com/code/prayag1771/ntl-c05-source-audit)
- [Do public passages teach the model, or the source they came from?](https://www.kaggle.com/code/prayag1771/ntl-c06-source-bias)
- [Extra matched passages for sibling models](https://www.kaggle.com/code/prayag1771/ntl-e06-extra-data)
- [How should the passages of the public pool be weighted?](https://www.kaggle.com/code/prayag1771/ntl-c07-pool-weights) (with the weights the pool comes with)
- [Olmo-3.1-32B in 4 bits, made on a free CPU](https://www.kaggle.com/code/prayag1771/ntl-q01-olmo-nf4) (a backup input for the public pipeline)
- [Classic imitators: letter and word statistics for 18 authors](https://www.kaggle.com/code/prayag1771/ntl-c09-ngram-imitators)
- [Do published imitators know something the best public system does not?](https://www.kaggle.com/code/prayag1771/ntl-c08-class-lm) (hardly)
- [Does a model repeat itself?](https://www.kaggle.com/code/prayag1771/ntl-c10-known-answers) Passages next to known answers on the same topic (nothing new for the ensemble)
- [Which training recipe suits the reader?](https://www.kaggle.com/code/prayag1771/ntl-x01-recipes) (eight recipes, none proven better than the first one)
- [Does a contrastive loss help the reader?](https://www.kaggle.com/code/prayag1771/ntl-x03-contrastive) (better probabilities, but no more right answers in the system)
- [Can a passage borrow companions?](https://www.kaggle.com/code/prayag1771/ntl-c11-borrowed-companions) (no: public passages on the same topic mislead the reader)
- [Can a reader learn from the test passages themselves?](https://www.kaggle.com/code/prayag1771/ntl-p01-learn-from-test) (much better alone, but nothing new for the ensemble)
- [What does my reader add to the four large public ones?](https://www.kaggle.com/code/prayag1771/ntl-c12-unseen-texts) (0.006 to 0.008 on passages that none of them has seen)
- [Which way of imitating the authors works best?](https://www.kaggle.com/code/prayag1771/ntl-g01-imitation-pilot) The best design reads a passage once, shifts the scores of every next word for all 18 models at the same time, and must also find the author from every quarter of a passage. A small one adds 0.003 to 0.005 to the public system, while a reader trained for the same time adds nothing. Training the same design twice changes the gain by up to 0.0016, so most designs cannot be told apart.
- [The large version of that imitator, Qwen3-4B on two GPUs](https://www.kaggle.com/code/prayag1771/ntl-g03-imitator-qwen3-4b) (much better alone, no more useful to the ensemble)
- [Which answers share a prompt? Ways to decide, compared](https://www.kaggle.com/code/prayag1771/ntl-c15-prompt-groups), with [these embeddings](https://www.kaggle.com/code/prayag1771/ntl-c14-prompt-embeddings) (a pair model beats the public cut-off by 0.8 right answers per 100 passages)
- [Does the public pair reader help a strong system?](https://www.kaggle.com/code/prayag1771/ntl-c13-pair-reader) (no. Its log looks better than the truth, because for 15 of 150 prompts it used a version of the model that had seen them. The corrected numbers are in [NOTES.md](NOTES.md))
- [What does each of my models still add when the others are there?](https://www.kaggle.com/code/prayag1771/ntl-c16-all-together) (reader, imitator and the rule that all answers to one prompt have different authors: together 0.007 on a public system)
- [Is there a better way to put the models together?](https://www.kaggle.com/code/prayag1771/ntl-c17-final-judge) (free search, learned weights, decision trees and specialists: none proven better than a few round weights)
- [Is my reader better after a second training session?](https://www.kaggle.com/code/prayag1771/ntl-c18-second-session) (on newer passages +0.003, not proven: the first version stays)

First full scores: an unchanged copy of a public notebook with 0.775 got 0.761 from my account, and the same notebook with my models got 0.765. The second one ran again without changes and got 0.765 again, so its score does not seem to depend on the machine; the repeat of the first one is still running ([notes](NOTES.md#my-first-full-submission-0761-instead-of-0775-27-december-2026)). One possible reason for the gap, not proven: on some days Kaggle reads files attached as datasets 200 times slower than files attached as models ([measurements](NOTES.md#datasets-can-be-read-200-times-slower-than-models-28-december-2026)). My next notebook reads everything large from models.

Running: the scoring of my [submission notebooks](submissions/). Checked on my laptop and dropped: [how surprising every word is](jobs/c19-surprise) to small language models (0.425 alone, nothing new for the system; [the passages](https://www.kaggle.com/code/prayag1771/ntl-c19-passages)). Not planned any more: an imitator with Qwen3-14B on [a TPU](jobs/g02-imitator-qwen3-14b-tpu), because the 4B one adds no more than the small one.

Waiting for a machine: the Qwen3-14B reader ([jobs/r03-reader-qwen3-14b-tpu](jobs/r03-reader-qwen3-14b-tpu)) for a free Colab TPU.

## Running it

The simplest way is to open one of the notebooks above on Kaggle. To launch jobs from the command line, clone this repository into a folder next to `pipeline/` from [kaggle-competitions](https://github.com/prayag-1771/kaggle-competitions), then run:

```bash
python pipeline/runner.py step name-that-llm/jobs/b01-classic
```

Competition data is not included. Download it from Kaggle after accepting the rules.
