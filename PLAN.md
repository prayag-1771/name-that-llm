# Plan

Solo. The competition closes on 14 January 2027. Everything runs on free machines: 30 GPU hours and, once my account is verified, 20 TPU hours per week on Kaggle, plus free Colab machines when there are any.

Approximate medal lines on 25 December: gold 0.806, silver 0.771, bronze 0.768. The best public notebook scores 0.784.

## The steps, and where this stands

| Step | State |
|---|---|
| 1. Understand the problem, data and metric | done, see [NOTES.md](NOTES.md) |
| 2. Find the best existing solutions | done, checked again every day |
| 3. Validation and a simple baseline from start to finish | done; the baseline waits for the identity check of my account |
| 4. Try very different methods on the same folds | **nearly done**: word statistics, encoders, readers, imitators, learning from the test passages |
| 5. Improve the best two or three, one change at a time | **starting**: ten training recipes for the reader |
| 6. Tune settings | later |
| 7. Train the final models at full size | readers of 14B to 36B on a TPU, longer training of the 4B reader |
| 8. Mix, leave out what does not help, submit | the notebook with my first reader is built |

A change is accepted only if the low end of its 90% range is above zero, measured by resampling whole prompts. What counts is what a model adds to a strong public system, not its score alone.

## Next runs, in order

1. **Are compiled layers faster in the real trainer?** (`t06`, a few minutes)
2. **Which training recipe is best?** (`x01`) Ten short trainings of a small reader: siblings side by side, extra data, trusted sources only, prompts that most models answered, random parts of passages, all layers, a higher learning rate, no label smoothing, and one repetition to show the noise.
3. **The 4B reader trains on** (`r08`) with the best recipe. It learned from 345,000 passages so far, and every doubling added about 0.04. The faster trainer should manage more than that in one more session.
4. **An own imitator** (`g03`), but only if the running comparison (`g01`) shows that it adds more than the published ones, which add 0.002.
5. **Large readers on a TPU** (`r05` Phi-4, `r06` Qwen2.5-32B, `r07` Seed-OSS-36B), as soon as the account is verified. They start by themselves.
6. **Check runs of the two submission notebooks**: the public pipeline with a time guard (`s01`), and the same with my reader mixed in (`s02`).

## Decided

- Published imitators, word statistics and my encoders add too little to the strong system. They stay out.
- Learning from guessed test passages makes a reader much better alone but tells the system nothing new. It stays out, unless there is time left at the end.
- Every submission ends its optional stages after 8.4 hours, because a run longer than 9 hours gets no score.

## At the end

Two final picks: the version with the best cross-validation, and the safest one. The public leaderboard moves by 0.002 to 0.006 between identical runs, so it does not decide.
