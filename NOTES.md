# Name That LLM

[Competition page](https://www.kaggle.com/competitions/name-that-llm) · solo · **current step: 4, trying very different methods**

## Problem
Given a passage of 40 to 250 words, name the model that wrote it, out of 18 (OpenAI 5, Anthropic 5, Google 4, ZAI 2, Qwen 1, Moonshot AI 1).

## Data
- Train: 2,699 passages for 150 prompts, so roughly 18 answers per prompt.
- Hidden test: about 4,000 passages, all written for prompts that are **not** in train. `prompt_id` is not given for test.

## Metric
Balanced accuracy: the average recall over the 18 models. The mix of models differs between the public and private leaderboards.

## Rules that affect the work
- Code competition: notebook only, 9 hours at most on CPU or GPU, internet off, output `submission.parquet`.
- 5 submissions a day, 2 final submissions, teams of up to 5.
- Public external data and pretrained models are allowed if they are freely available to everyone.
- Training text you generate yourself is allowed within a reasonable cost and need not be published. The free Kaggle Benchmarks quota must not be used for it. Public datasets that were made that way may be used (host answers, 28 and 29 Oct 2026).
- No hand labelling of test data. No private code sharing outside the team.
- AI coding assistants are allowed, public community datasets and public model weights on Kaggle may be used, and relationships between test passages may be used (host answers, Oct and Nov 2026).
- Final deadline: 14 January 2027, 23:59 UTC. Participants report 6 January as the entry and team-merge deadline.

## Validation
Folds must be split by `prompt_id`, because test prompts are new. In one public report the same model scored 0.130 with random folds and 0.299 with prompt-grouped folds.

The hidden test appears to hold only one or two passages per prompt, so validation should also sample one or two per prompt. Tricks that rely on seeing all 18 answers look strong offline and have failed on the leaderboard.

## What the community has found
Public results, read on 25 December 2026. None of these are my own measurements.

| Approach | Balanced accuracy |
|---|---|
| Chance | 0.056 |
| TF-IDF with a linear model | about 0.30 |
| Small LoRA readers trained only on competition data | 0.37 to 0.40 |
| ModernBERT with public extra data | 0.55 on the leaderboard |
| 14B LoRA readers with public extra data | 0.62 to 0.65 |
| 27B LoRA reader with public extra data | 0.67 on the leaderboard |
| Large public ensembles | 0.75 to 0.773 on the leaderboard |

- More training passages helped more than anything else at small scale.
- Readers that see several answers to one prompt together gave the largest recent gains.
- Most errors pick the wrong model from the right family. Gemini 3.7 Flash against 3.8 Flash is close to a coin flip.
- Identical code has scored up to 0.012 apart, so gains below about 0.01 on one submission prove little.
- Offline scores of the public systems are 0.035 to 0.055 above their leaderboard scores. Two authors blame pool texts written for the training prompts, and one found that the loss is almost all between sibling models of the same company.
- Many people added a member that helped offline and lost on the leaderboard. Removing parts behaved the same in both places. An offline test on a weaker system than the one being submitted is not good enough.
- The amount of training text matters most for one reader: the same 27B model scored 0.596 with 29,000 generated passages and 0.711 with 250,000. Another 80,000 added about 0.01.
- Mixture-of-experts readers did worse than plain ones of the same size, and small readers from other model families added nothing over more Qwen readers.
- Reading a passage with GLM-5.3's own public weights is worth about 0.048 on the leaderboard, the largest single part of the public system.
- Disk speed differs up to 13 times between Kaggle sessions, so a notebook close to 9 hours can time out. Every late stage needs a time check.
- The passages have been flattened to plain text: no headings, lists, code blocks or line breaks. Punctuation habits, word choice, sentence rhythm and length are what remain.

## Similar past competition
[LLM - Detect AI Generated Text](https://github.com/rbiswasfc/llm-detect-ai), first-place code. The team's repository shows:
- a lot of extra training text, generated with many different fine-tuned models
- two LoRA-tuned LLM classifiers trained on different data mixes
- a DeBERTa-v3-large trained with a ranking loss instead of plain classification
- an embedding model trained with a contrastive loss, used to find the nearest known texts

The same pattern applies here: more varied data first, then a few models that work in different ways.

## My own measurements
| Date | What | Balanced accuracy (folds by prompt) |
|---|---|---|
| 25 Dec | Word TF-IDF with a linear model | 0.322 |
| 25 Dec | Character TF-IDF with a linear model | 0.312 |
| 25 Dec | Writing style only: punctuation, rhythm, small words | 0.328 |
| 25 Dec | Average of the three | 0.352 |
| 25 Dec | ModernBERT-base trained on the Open Pool only | 0.548 |
| 25 Dec | The same, then 3 epochs on competition data | 0.558 |
| 25 Dec | Average of those two | 0.566 |
| 25 Dec | DeBERTa-v3-base, same recipe, both stages averaged | 0.511 |
| 25 Dec | ModernBERT and DeBERTa averaged | 0.578 |
| 25 Dec | ModernBERT-base trained longer, on up to 455,795 pool rows | 0.550 |
| 25 Dec | All three encoders averaged | **0.590** |

- Random folds give the word model 0.122 instead of 0.322, so they cannot be used here.
- The laptop and Kaggle give identical predictions for all four classic models.
- Almost all of the jump from 0.352 comes from the extra public data. Fine-tuning on the competition data adds about 0.009, which is not proven yet.
- Weakest classes for ModernBERT: glm-5.3 (16% found), glm-5.3-flash (33%), claude-fable-5 (35%), gemini-3.7-flash and gemini-3.8-flash (49% each).
- [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) audit: 482,593 rows, no exact copies of training passages, but 26,637 rows cover the same topic as a training prompt (similarity 0.2 or more). They are removed before training. At that threshold 98% of true same-prompt pairs are caught.

- Training ModernBERT longer on more pool data did not help: 0.550 against 0.566 for the short run. As a third member it lifts the average by 0.012 (90% range 0.000 to 0.023), which is borderline.
- Reading answers to one prompt together helps a lot. In short trials, pairs beat single answers by 0.066 with Qwen3-4B (90% range 0.051 to 0.080). This uses the known prompt, which the hidden test does not give.
- The Open Pool has 41,649 usable prompt groups with 279,377 passages, so such readers can be trained on it.

## Best public notebooks, checked on 25 December 2026
- [0.773](https://www.kaggle.com/code/omerfarukmerey/0-773-four-bi-cluster-readers-gemma-4-31b-nf4) by omerfarukmerey uses four large cluster readers. Two of its inputs are private.
- [ntllm 0778](https://www.kaggle.com/code/posuto/ntllm-0778-four-bicl-gemma4-w55-pair) by posuto uses public copies of those two inputs and adds a Qwen3-14B pair reader. The score is taken from its title; I have not run it yet.

## Leaderboard on 25 December 2026
11,378 teams. First place 0.857, second 0.848, eleventh 0.834, median 0.677.
