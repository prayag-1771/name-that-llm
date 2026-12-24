# Name That LLM

[Competition page](https://www.kaggle.com/competitions/name-that-llm) · solo · **current step: 2, studying existing solutions**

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
- No hand labelling of test data. No private code sharing outside the team.
- Final deadline: 14 January 2027, 23:59 UTC. The entry deadline still has to be confirmed.

## Validation
Folds must be split by `prompt_id`, because test prompts are new.
