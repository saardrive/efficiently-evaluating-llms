# Project tasks

Final project for the course on reliability in learning systems. It builds on the paper *Efficient Evaluation of LLM Performance with Statistical Guarantees* (Wu, Nair & Candès, [arXiv:2601.20251](https://arxiv.org/abs/2601.20251)).

Course deliverables, from the final-project guidelines on Moodle:
- a 10-minute talk
- a report of up to 8 pages
- code that reproduces the experiments

## Tasks

- [ ] **1. Everybody reads the article.**

- [ ] **2. Build a presentation (~10 minutes, ~10 slides).** Suggested split from the course guidelines:
  - background and problem setup (~2 slides)
  - the paper (~4–5 slides)
  - our proposal and preliminary results (~3–4 slides)

- [ ] **3. Think about how to extend the article.**
  - Saar's idea: compare two models, old vs. new. Estimate the accuracy *gap* by asking both models the same questions (paired sampling).
  - Preliminary results are in [paired_comparison/README.md](paired_comparison/README.md).
  - Paired sampling already beats running FAQ separately on each model.
  - A natural next step is a *paired FAQ* that runs FAQ directly on the per-question difference.

- [ ] **4. Write explanations of the key terms, for follow-up questions.** For example:
  - confidence interval, coverage, standard error
  - finite-population correction
  - stratification and Neyman allocation
  - factor model
  - active inference / Pro-Active Inference
  - inverse probability weighting
  - effective sample size

- [ ] **5. Suggested FAQ improvement: use *known* similarities between models.**
  - If we have prior knowledge about the model family, use it.
  - Example: we are currently evaluating GPT-5.6 and already have the answers of GPT-5.5. Give those answers more weight:
    - when choosing which questions to query
    - when estimating the new model's performance (e.g., as a prior or as a control variate)
  - This connects to task 3: the older sibling's answers are the strongest possible "history" for the new model.
