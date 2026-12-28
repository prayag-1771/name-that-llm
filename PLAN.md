# Plan

Solo. The competition closes on 14 January 2027. Everything runs on free machines: 30 GPU hours and 20 TPU hours per week on Kaggle (my account passed the identity check on 26 December), plus free Colab machines when there are any.

Approximate medal lines on 29 December: gold 0.823, silver 0.780, bronze 0.779 (three days earlier 0.813, 0.775 and 0.769). The best public notebook scores 0.780. (Until 26 December this plan said 0.792. That number came from a title and was not a score, see [NOTES.md](NOTES.md).) My first aim is that my runs reach those 0.780 at all, then 0.79 to 0.80 with my own readers and a better use of Kimi.

## The steps, and where this stands

| Step | State |
|---|---|
| 1. Understand the problem, data and metric | done, see [NOTES.md](NOTES.md) |
| 2. Find the best existing solutions | done, checked again every day |
| 3. Validation and a simple baseline from start to finish | done; the baseline scored 0.342 on the public leaderboard (own test: 0.352) |
| 4. Try very different methods on the same folds | done: word statistics, encoders, readers, imitators, learning from the test passages. Readers and imitators win |
| 5. Improve the best two or three, one change at a time | imitator: seven changes tested, no further training planned; reader: seven training recipes tested, none beats the base one; borrowed company for a passage does harm; better prompt groups found; **now**: how much each part adds on top of the others |
| 6. Tune settings | later |
| 7. Train the final models at full size | 4B imitator done; next a second training session for the 4B reader, then readers of 14B to 36B on a TPU |
| 8. Mix, leave out what does not help, submit | the notebook with my first reader is built |

A change is accepted only if the low end of its 90% range is above zero, measured by resampling whole prompts. What counts is what a model adds to a strong public system, not its score alone.

## Next runs, in order

1. **Speed tests: done** (`t06`, `t07`). Compiled layers save a tenth for the reader and nothing for the imitator. The 4B imitator fits into the memory of a free GPU with small batches and reads 8.1 passages per second.
2. **Which imitator is best? Done** (`g01`). One read for all authors works, and the best of six designs also has to find the author from every quarter of a passage. After 45 minutes on one GPU it adds 0.003 to 0.005 to the public system. A higher learning rate and a larger trained part do not help.
3. **Which training recipe is best for the reader? Done** (`x01`). Eight short trainings of a small reader: none of the changes is proven better than the usual recipe. A larger trained part and a higher learning rate are worse.
4. **Can every passage get more company? Done: no** (`c11`). What my reader adds to the public system comes from the other answers it sees next to a passage: 0.001 when it reads a passage alone, 0.010 with three true companions. Public passages on the same topic do not work as companions, they mislead the reader. So wrong groups cost about as much as true companions bring.
5. **What does my reader add to the large public ones? Done** (`c12`). On passages that none of them has seen it adds 0.006 to 0.008 to the four large readers, before fine-tuning and read in groups. The fine-tuned version adds nothing there.
6. **The last round for the imitator: done** (`g01`). Reading up to four answers to one prompt in a row helps the public system by 0.0026 more than the plain design, but my reader already brings most of that. Complete prompts are not proven better. Training the same design twice changed the gain by up to 0.0016, so I trust no smaller difference between two trainings.
7. **Which answers share a prompt? Done** (`c14`, `c15`). A small model that decides pair by pair, from words and one embedding, gets the whole group right for 87 to 95% of the passages, the public way for 65 to 86%. That is worth 0.8 more right answers per 100 passages to a reader, at no extra time. On the leaderboard, readers alone moved from 0.653 to 0.696 by better groups (measured by prvsiyan). The best way goes into my submission notebook, with the public way as a fallback. At the end comes a free rule: all answers to one prompt have different authors (+0.001 on the public system).
8. **Does the public pair reader help? Done: no** (`c13`). Next to my own reader it adds nothing, on newer passages it adds nothing either, and with the 40 to 45% of the vote that some public notebooks give it, it costs about a point. The run's own log looks better than that, because for 15 of the 150 prompts it used a version of the model that had seen them. It stays out.
9. **The two large trainings.** The 4B imitator (`g03`) is **done**: much better alone than the small one, but it adds the same 0.005 to the public system, so it gets no second session. The second session of the 4B reader (`r08`) is **done** too (27 December): 0.654 instead of 0.651 alone, and nothing proven inside the system, so the first version stays. `c18` confirms it on newer passages (+0.0032, -0.0026 to 0.0087: not proven). More training of the same kind is not planned any more.
10. **All models on top of each other: done** (`c16`). My reader, then my imitator, then the rule of different authors add 0.007 to an older public system, and about the same to the four large readers on passages nobody has learned from. For both models the version before fine-tuning is the safer one. The submission notebook now uses the reader (0.2 over all models, 0.2 inside companies) and the imitator (0.2 inside companies only).
    Four cleverer ways to put them together (free search, learned weights, decision trees, specialists per company) are **done** too (`c17`): none is proven better than the round weights.
11. **Large readers on a TPU**: see steps 17 and 18.
12. **Check runs of the two submission notebooks** (`s01` runs before the long reader training, so that a strong submission is possible this week): the best public pipeline, unchanged (`s01`), and the same with my reader and imitator mixed in (`s02`). `s01` passed its check run on 27 December: it runs on my account, writes a valid answer file, and was submitted the same day (its score is the reference for `s02`). That run has only three test passages, so just the first stage and short tests of two of the four large readers ran. `s02` has its final models. Its first check run on 27 December stopped because one step read a 15 GB model too slowly from Kaggle's network drive; that is changed, the second check run passed, and version 3 was submitted the same evening. While it is scored, `ntl-code` must not be run again. Both notebooks are checked without a time limit of my own, in case Kaggle applies such a limit to the scored run too. The pipeline stops by itself before the 9-hour limit and keeps the answers of the last finished stage.
13. **A contrastive loss for the reader: done** (`x03`). Passages by the same author should lie close together, all others far away. The strongest of three versions gives better probabilities (+0.016, 0.005 to 0.027), but no more right answers, and inside the public system it is worth the same as the base recipe. It gets no large training.
14. **The next submission notebook** (`s03`). The unchanged public notebook (`s01`) scored 0.761 instead of its 0.775, the one with my models (`s02`) 0.765. Both run a second time without changes, to see how much the machine matters (see [NOTES.md](NOTES.md)). Both got exactly the same score again. `s03` has the four large readers with equal weights, copies the files of later stages in advance, and ends Kimi in time. It passed its check run and was submitted on 28 December, 03:32 (Indian time). A further test loaded a model (Qwen3-4B) from such copies: same weights, same answers.
    **The one after that** (`s04`) reads all large files from models instead of datasets. On 28 December datasets came at 0.4 to 4 MB per second and models at 70 to 1,065, so a reader could be lost only because its file arrives too late (see [NOTES.md](NOTES.md)). Its check run loads Mistral, Gemma and the 27B reader for real.
    `s03` scored 0.756, less than `s02`. Before anything else is added, `s05` and `s06` find out which step of the scored run fails, if any ([checkup.py](checkup.py)).
15. **How surprising is every word? Done: no** (`c19`, on the laptop in the night of 27 December). A small network that sees how expected every word was, and the form of the words, gets 0.425 alone, but adds nothing to the strong systems with either judge.

16. **A new base** (`s07`, `s08`). The best public notebook has 0.780 now. `s07` is that notebook unchanged, `s08` the same with my reader and imitator. Both were submitted on 28 December at 15:16 (Indian time). `s08` got 0.766 and `s07` 0.764: the unchanged notebook probably runs out of time on my account and loses its last steps. `s13` is `s07` with a time limit for Kimi, and all later notebooks have that limit too. Next to strong readers my two small models are not a proven gain (see [NOTES.md](NOTES.md)), so there will also be a version without them.
    `s04` got 0.711, `s05` and `s06` a system error. All of them, and `s03`, copied files in advance (`near.py`), which is dropped now.
    `s14` is `s13` with faster loading ([quick_read.py](quick_read.py)). On a slow machine the public notebook probably loses two of its four strong readers, because it loads them with a single reader. If `s14` comes close to 0.780, that was the reason. All later notebooks have it as well.
17. **The first large reader** (`r05`, Phi-4). **Done:** +0.011 for the strong system (0.005 to 0.017). `s10` is `s08` with this reader at 30%. It passed its check run on 28 December and is submitted on the 29th.
18. **More large readers.** Muse Glimmer 30B (`r09`) waits for a TPU, then Mistral-24B, Qwen2.5-32B and Seed-OSS-36B follow in one session (`r10`). At most one or two of them fit into the time of a submission next to Phi-4, so the best ones go in.

## Decided

- Published imitators, word statistics and my encoders add too little to the strong system. They stay out.
- Learning from guessed test passages makes a reader much better alone but tells the system nothing new. It stays out, unless there is time left at the end.
- The final notebook builds on the best public pipeline (0.780 on 28 December, by several authors, see [NOTES.md](NOTES.md)). My own models follow after its first blend, and only if enough time is left.
- A run longer than 9 hours gets no score. The notebook saves its answers after every stage, stops after 8 hours and 40 minutes, and keeps the last finished stage.

## At the end

**Dates.** The last submission counts until 14 January, 23:59 UTC (15 January, 05:29 in India). Runs wait for hours or days in Kaggle's line, and a scored run takes up to 9 hours. So the last trainings end by 9 January, both final candidates have their scores by 11 January, and the days after that are a reserve. The two final submissions must be picked by hand on the page.

Two final picks: the version with the best cross-validation, and the safest one. The mix of models is different on the final leaderboard, so one of them should not depend on evenly balanced answers. The public leaderboard moves by 0.002 to 0.006 between identical runs, so it does not decide.
