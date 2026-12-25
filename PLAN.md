# Plan

Solo. The competition closes on 14 January 2027. Everything runs on free machines: 30 GPU hours and, once my account is verified, 20 TPU hours per week on Kaggle, plus free Colab machines when there are any.

Approximate medal lines on 25 December: gold 0.806, silver 0.771, bronze 0.768. The best public notebook scores 0.785.

## The steps, and where this stands

| Step | State |
|---|---|
| 1. Understand the problem, data and metric | done, see [NOTES.md](NOTES.md) |
| 2. Find the best existing solutions | done, checked again every day |
| 3. Validation and a simple baseline from start to finish | done; the baseline waits for the identity check of my account |
| 4. Try very different methods on the same folds | done: word statistics, encoders, readers, imitators, learning from the test passages. Readers and imitators win |
| 5. Improve the best two or three, one change at a time | **now**: five changes to the imitator, six to the training of the reader |
| 6. Tune settings | later |
| 7. Train the final models at full size | a 4B imitator and a second training session for the 4B reader, then readers of 14B to 36B on a TPU |
| 8. Mix, leave out what does not help, submit | the notebook with my first reader is built |

A change is accepted only if the low end of its 90% range is above zero, measured by resampling whole prompts. What counts is what a model adds to a strong public system, not its score alone.

## Next runs, in order

1. **Speed tests: done** (`t06`, `t07`). Compiled layers save a tenth for the reader and nothing for the imitator. The 4B imitator fits into the memory of a free GPU with small batches and reads 8.1 passages per second.
2. **Which imitator is best?** (`g01`) The first round showed that one read for all authors works: after 45 minutes on one GPU it adds 0.004 to the public system. Its calculation is now faster. Three changes are tested against it, one at a time: the author must also be found from every quarter of a passage; only models of the same company are rivals; authors may also differ in how closely they follow what the language model expects. Two more runs test how to learn faster: twice the learning rate, and a larger trained part.
3. **Which training recipe is best for the reader?** (`x01`) Eight short trainings of a small reader: the usual recipe, only models of the same company as rivals, a larger trained part, extra data, prompts that most models answered, random parts of passages, other passages (to show the noise), and twice the learning rate.
4. **The two large trainings, side by side:** a 4B imitator (`g03`) with the best design, and the 4B reader (`r08`), which trains on with the best recipe. The reader learned from 345,000 passages so far, and every doubling added about 0.04.
5. **Large readers on a TPU** (`r05` Phi-4, `r06` Qwen2.5-32B, `r07` Seed-OSS-36B), as soon as the account is verified. They start by themselves.
6. **Check runs of the two submission notebooks**: the best public pipeline, unchanged (`s01`), and the same with my reader mixed in (`s02`). It stops by itself before the 9-hour limit and keeps the answers of the last finished stage.

## Decided

- Published imitators, word statistics and my encoders add too little to the strong system. They stay out.
- Learning from guessed test passages makes a reader much better alone but tells the system nothing new. It stays out, unless there is time left at the end.
- The final notebook builds on the public one with four large readers and a pair reader (0.785). It has one large reader less than the version before, so my own models get that time.
- A run longer than 9 hours gets no score. The notebook saves its answers after every stage, stops after 8 hours and 40 minutes, and keeps the last finished stage.

## At the end

Two final picks: the version with the best cross-validation, and the safest one. The public leaderboard moves by 0.002 to 0.006 between identical runs, so it does not decide.
