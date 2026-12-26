# Plan

Solo. The competition closes on 14 January 2027. Everything runs on free machines: 30 GPU hours and, once my account is verified, 20 TPU hours per week on Kaggle, plus free Colab machines when there are any.

Approximate medal lines on 25 December: gold 0.806, silver 0.771, bronze 0.768. The best public notebook scores 0.792 (26 December).

## The steps, and where this stands

| Step | State |
|---|---|
| 1. Understand the problem, data and metric | done, see [NOTES.md](NOTES.md) |
| 2. Find the best existing solutions | done, checked again every day |
| 3. Validation and a simple baseline from start to finish | done; the baseline waits for the identity check of my account |
| 4. Try very different methods on the same folds | done: word statistics, encoders, readers, imitators, learning from the test passages. Readers and imitators win |
| 5. Improve the best two or three, one change at a time | imitator: five changes tested, two more to come; reader: seven training recipes tested, none beats the base one; borrowed company for a passage does harm; **now**: finding out better which answers share a prompt |
| 6. Tune settings | later |
| 7. Train the final models at full size | a 4B imitator and a second training session for the 4B reader, then readers of 14B to 36B on a TPU |
| 8. Mix, leave out what does not help, submit | the notebook with my first reader is built |

A change is accepted only if the low end of its 90% range is above zero, measured by resampling whole prompts. What counts is what a model adds to a strong public system, not its score alone.

## Next runs, in order

1. **Speed tests: done** (`t06`, `t07`). Compiled layers save a tenth for the reader and nothing for the imitator. The 4B imitator fits into the memory of a free GPU with small batches and reads 8.1 passages per second.
2. **Which imitator is best? Done** (`g01`). One read for all authors works, and the best of six designs also has to find the author from every quarter of a passage. After 45 minutes on one GPU it adds 0.005 to the public system. A higher learning rate and a larger trained part do not help.
3. **Which training recipe is best for the reader? Done** (`x01`). Eight short trainings of a small reader: none of the changes is proven better than the usual recipe. A larger trained part and a higher learning rate are worse.
4. **Can every passage get more company? Done: no** (`c11`). What my reader adds to the public system comes from the other answers it sees next to a passage: 0.001 when it reads a passage alone, 0.010 with three true companions. Public passages on the same topic do not work as companions, they mislead the reader. So wrong groups cost about as much as true companions bring.
5. **What does my reader add to the large public ones?** (`c12`) They have never seen the 6,486 passages of this test, so it is a fair judge without a submission.
6. **The next round for the imitator** (`g01`): complete prompts only, and passages of one prompt read in a row.
7. **Which answers share a prompt?** `c14` computes two embeddings of passages with known prompts, `c15` compares ways to decide on a free CPU. The best one goes into my submission notebook, with the public way as a fallback. At the end comes a free rule: all answers to one prompt have different authors (+0.001 on the public system).
8. **What does the public pair reader know?** (`c13`) The best public notebooks give it 45% of the vote, but the offline judge does not contain it. This run reads the training passages with it, out of fold, and shows whether my reader still helps next to it.
9. **The two large trainings:** a 4B imitator (`g03`) with the best design, running since 26 December, and the 4B reader (`r08`), which trains on with the best recipe. The reader learned from 345,000 passages so far, and every doubling added about 0.04.
10. **All models on top of each other** (`c16`), as soon as the imitator is ready: pair reader, my reader, my imitator, then the rule. This decides the weights in my submission notebook.
11. **Large readers on a TPU** (`r05` Phi-4, `r06` Qwen2.5-32B, `r07` Seed-OSS-36B), as soon as the account is verified. They start by themselves.
12. **Check runs of the two submission notebooks**: the best public pipeline, unchanged (`s01`), and the same with my reader mixed in (`s02`). It stops by itself before the 9-hour limit and keeps the answers of the last finished stage.

## Decided

- Published imitators, word statistics and my encoders add too little to the strong system. They stay out.
- Learning from guessed test passages makes a reader much better alone but tells the system nothing new. It stays out, unless there is time left at the end.
- The final notebook builds on the best public one, now with five large readers and a pair reader (0.792). My own models follow after the pair reader, and only if less than 6.5 hours have passed.
- A run longer than 9 hours gets no score. The notebook saves its answers after every stage, stops after 8 hours and 40 minutes, and keeps the last finished stage.

## At the end

Two final picks: the version with the best cross-validation, and the safest one. The public leaderboard moves by 0.002 to 0.006 between identical runs, so it does not decide.
