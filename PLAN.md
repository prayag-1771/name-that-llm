# Plan, 25 December 2026

Solo. 21 days left. "Scale up in the last 2-3 weeks" does not fit: the competition is already inside them, so small-model testing is compressed to about week 1.

Approx medal lines today (public LB, usual Kaggle formula): gold ~0.803 (rank 32), silver ~0.768 (568), bronze ~0.766 (1137). 267 teams tie at 0.769, so a copied notebook sits on the silver/bronze edge and can fall either way on private.

A. Safety net: run the best public pipeline myself. Update, 25 December: use posuto's 0780 notebook, whose inputs are all public, instead of the 0.773 one below.
   - 0.773 (omerfarukmerey, four bi-cluster readers) needs two private NF4 copies; public copies: chesteryuan Mistral, naotaka1128 Gemma-4 text. 0.769 = three readers.
   - 5 h 15 min in a good run, same family has timed out at 9 h (disk speed lottery).
B. Validation: prompt-grouped folds, 1-2 passages per prompt, 300 repeated draws. Accept a change only if the low end of its 90% range, from resampling whole prompts, is above zero (`compare()` in validate.py). Done.
C. Go wide, same folds: TF-IDF/SVC, style features, embeddings + linear, ModernBERT/DeBERTa, 8B-14B LoRA, likelihood features. Value = what it adds to the public stack, not its solo score.
D. Where the gain is: 63% of errors are inside the right family; perfect sibling choice would give ~0.898. Hardest: gemini 3.7 vs 3.8 flash, glm-5.3 vs flash, claude-fable-5.
   Ideas: sibling-only readers trained on Open Pool pairs; bi-cluster reader of my own with a different backbone; prompt recovery; contrastive embedding + nearest neighbours; a ranking loss (both used by the winners of the AI-text detection competition).
E. Final 2 picks: one safest by CV, one best blend.

Known dead ends: Hungarian/one-author-per-prompt assignment on test, ModernBERT-large, more LoRA members of the same kind, tiny weight tuning.
Leak traps: public adapters may have seen train rows, so their train scores are inflated. Fit TF-IDF inside the fold.
Compute: 30 GPU h/week + 20 TPU h/week. One full submission may cost 5-9 h; check whether scoring reruns count against quota before planning.
