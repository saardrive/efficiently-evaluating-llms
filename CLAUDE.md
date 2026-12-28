# CLAUDE.md

## What this repo is

This is a fork of the authors' code for *Efficient Evaluation of LLM Performance with Statistical Guarantees* (Wu, Nair & Candès, arXiv:2601.20251):
- upstream: `skbwu/efficiently-evaluating-llms`
- our fork: `saardrive/efficiently-evaluating-llms`

We use it for a group final project in a Technion course on reliability in learning systems (conformal prediction, PPI, active inference, etc.).

**Course deliverables:**
- a 10-minute talk (~10 slides)
- a report of up to 8 pages, 11pt, with these sections:
  - Abstract
  - Background
  - The paper and its limitations
  - Creative extension (the core)
  - Results
  - Conclusion and future work
  - References
- code that reproduces our experiments

Open tasks live in [tasks.md](tasks.md). Check it, and update checkboxes when a task is finished.

## The paper in one paragraph

FAQ (Factorized Active Querying) estimates one LLM's accuracy on a fixed question bank (e.g. MMLU-Pro, 12,032 questions) from a small query budget. It works in four parts:
- A Bayesian factor model fit on historical models' 0/1 answer matrices predicts the new model's per-question correctness.
- A hybrid sampling policy (variance reduction mixed with active learning) picks which questions to query, with replacement and probability q_i.
- An inverse-probability-weighted correction of the model's prediction gives an unbiased estimate.
- "Pro-Active Inference" (a finite-population extension of Zrnic & Candès' active inference) gives an asymptotically valid Wald interval.

The main FAQ code is `faq_final.py`. Data is in `data/processed/*.zip`, with M1 = historical models and M2 = new/test models. Factors are in `factor_models/`, and the tuned settings are in `logs/val/best_settings.csv`.

## Our work

Everything we add goes in its own top-level folder. Do not edit the authors' files.

- **`paired_comparison/`** (Saar's direction): estimate the accuracy *gap* between two related models by asking both the same questions.
  - It compares four methods: Independent uniform, Paired uniform, Paired stratified (8 strata by historical disagreement, Neyman allocation) and Independent FAQ.
  - Main finding: pairing saves about 1.7× in queries over independent sampling and beats running FAQ separately on each model.
  - Stratification adds only 0–5%.
  - Full write-up: [paired_comparison/README.md](paired_comparison/README.md). Read it before working on this direction.
- **Candidate extensions** (see tasks.md):
  - paired FAQ, i.e. FAQ on the per-question difference
  - using a known sibling model, e.g. the previous version, as a prior or control variate
  - anytime-valid confidence sequences for early stopping

## Conventions

- **Simulation-based evaluation.** All answers are known, so a "query" is a lookup and the ground truth is the full-bank mean. Report:
  - mean 95% interval width
  - empirical coverage
  - bias and RMSE over many repetitions

  Fix seeds, and say how many repetitions were run.
- **No leakage.** History (M1) may shape sampling and priors. Target models come from M2, or are left out of M1 (see `paired_comparison/qwen_example.py`).
- **Environment.** Use `environment.yml` (conda env `faq-eval`) or `requirements.txt`. If you add a dependency, add it to `requirements.txt`; the yml installs from that file.
- **Large inputs are git-ignored.** `M1.csv` and `M2.csv` are over 100 MB and are unzipped locally from `data/processed/mmlu-pro.zip`. Never commit them.
- **Language.** Write docs and code comments in English with US spelling. Match the existing compact style of `paired_evaluation.py`.
- **Git.** Commit to our fork (`origin`). Never push to `upstream`. Do not add Claude `Co-Authored-By` lines or other AI attribution to commit messages.
