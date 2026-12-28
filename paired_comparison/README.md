# Paired comparison of two models (Saar's direction)

The paper's method (FAQ) estimates the accuracy of **one** model from a few hundred queries. In practice we usually want to **compare two models**, for example a new release against its predecessor or a 32B model against its 7B sibling. The target here is the accuracy **gap** B − A on MMLU-Pro, with a 95% confidence interval, under a small query budget.

**Key idea:** give both models the **same questions** (paired sampling). Related models agree on most questions, and a question where they agree contributes 0 to the gap and adds no noise. Only questions they disagree on carry signal.

## Setup

- **Data:** the authors' MMLU-Pro matrices (`data/processed/mmlu-pro.zip`). Each row is a model, each of the 12,032 columns is a question, and each cell is 1 if correct and 0 if not.
  - **M1:** 2,212 "historical" models (June to December 2024).
  - **M2:** 2,213 "new" models (December 2024 to March 2025).
  - All answers are known, so querying a question is simulated by looking it up, and the true gap is known exactly.
- **Pairs:** four pairs of related models taken from M2.

  | Pair | Model A | Model B | True gap (B − A) |
  |---|---|---|---|
  | Fusion | QwQ-32B-Coder-Fusion-7030 | QwQ-32B-Coder-Fusion-8020 | +10.00 pp |
  | R1 variant | DeepSeek-R1-Distill-Qwen-14B | same model, "abliterated-v2" | −27.52 pp |
  | DeepSeek sizes | DeepSeek-R1-Distill-Qwen-7B | DeepSeek-R1-Distill-Qwen-32B | +23.65 pp |
  | Qwen sizes | Qwen2.5-7B-Instruct-1M | Qwen2.5-14B-Instruct-1M | +13.45 pp |

- **Budgets:** 100, 300 and 900 questions per model, i.e. 200, 600 and 1,800 total responses.
- **No leakage:** M1 is used only to build strata and allocations. The target models come from M2.

## Methods

Every method reports estimate ± 1.96 × SE. They differ in how questions are chosen and how the SE is computed. N = 12,032, n = questions asked per model, and (1 − n/N) is the finite-population correction.

| Method | Question selection | Estimate and variance |
|---|---|---|
| **Independent uniform** | Two separate uniform draws without replacement, one per model | p̂_B − p̂_A. Variance = Var(p̂_A) + Var(p̂_B) |
| **Paired uniform** | One uniform draw; both models answer the same questions | Mean of d_i = y_B − y_A ∈ {−1, 0, +1}. Variance = (1 − n/N) s_d² / n |
| **Paired stratified** | Questions sorted by historical disagreement and split into 8 equal strata, then a uniform draw within each stratum with Neyman allocation | Σ W_h d̄_h. Variance = Σ W_h² (1 − n_h/N_h) s_h² / n_h |
| **Independent FAQ** (paper baseline) | The authors' adaptive, model-guided sampling (with replacement), run separately on A and B | FAQ estimate for B minus FAQ estimate for A. The two variances are added |

**Stratification details:**
- For each question, p is the fraction of M1 models that answer it correctly. The disagreement score is 2p(1−p)·H/(H−1), which is the probability that two random historical models disagree on that question.
- Allocation is proportional to stratum size × √(mean disagreement), with at least 2 queries per stratum.
- Questions that every model solves, or that every model fails, get few queries.

**FAQ details:**
- This is a CPU re-implementation of `faq_final.py` using the authors' factors (`factor_models/final/mmlu-pro/{U,V}_nfobs=None_p=1.0.pt`) and tuned settings (`logs/val/best_settings.csv`).
- It runs only at the authors' smallest budget, 2.5% (300 per model).

## Results: 2,000 simulated repetitions per cell (FAQ: 128)

Each repetition is one full, independent evaluation. Repeating it lets us measure the method itself:
- **Width:** the mean width of a single run's 95% interval.
- **Coverage:** the fraction of runs whose interval contains the true gap.

The average of 2,000 estimates is *not* a method output. It only checks that a method is unbiased.

### Mean 95% interval width (percentage points), averaged over the 4 pairs

| Responses | Independent | Paired | Stratified | FAQ |
|---|---|---|---|---|
| 200 | 26.2 | 20.2 | **19.5** | – |
| 600 | 15.0 | 11.5 | **11.2** | 12.9 |
| 1,800 | 8.4 | 6.5 | **6.3** | – |

### Per pair at 600 responses

Each CI below is the mean estimate ± the mean half-width.

| Pair | True gap | Method | Mean estimate | Mean CI | Coverage |
|---|---|---|---|---|---|
| Fusion | +10.00 | Independent | +9.98 | [+2.1, +17.8] | 94.9% |
| | | Paired | +9.96 | [+5.1, +14.8] | 95.5% |
| | | Stratified | +10.01 | [+5.1, +14.9] | 94.5% |
| | | FAQ | +10.21 | [+3.3, +17.1] | 95.3% |
| R1 variant | −27.52 | Independent | −27.69 | [−34.8, −20.6] | 93.9% |
| | | Paired | −27.42 | [−33.7, −21.2] | 94.6% |
| | | Stratified | −27.57 | [−33.6, −21.5] | 94.0% |
| | | FAQ | −26.67 | [−33.1, −20.2] | 94.5% |
| DeepSeek sizes | +23.65 | Independent | +23.73 | [+16.4, +31.0] | 94.9% |
| | | Paired | +23.56 | [+17.2, +30.0] | 94.9% |
| | | Stratified | +23.65 | [+17.4, +29.9] | 96.2% |
| | | FAQ | +23.63 | [+16.7, +30.5] | 96.9% |
| Qwen sizes | +13.45 | Independent | +13.49 | [+5.8, +21.2] | 95.0% |
| | | Paired | +13.49 | [+7.9, +19.1] | 95.5% |
| | | Stratified | +13.51 | [+8.2, +18.8] | 94.5% |
| | | FAQ | +13.50 | [+7.9, +19.1] | 94.5% |

All rows for every budget are in [paired_results.csv](paired_results.csv), and the plot is [paired_results.png](paired_results.png).

### What the numbers say

1. **Every method is valid.**
   - Bias is below 0.2 pp everywhere, except FAQ on R1 variant (see point 6).
   - Coverage is between 93.5% and 96.9%. With 2,000 repetitions the Monte Carlo SE of a coverage value is about 0.5 pp. With FAQ's 128 repetitions it is about 1.9 pp.
2. **Pairing is the main gain.** For the same width, independent sampling needs (width ratio)² times more questions:
   - Paired saves about **1.7×** on average.
   - Stratified saves about **1.8×**.
   - FAQ saves only about **1.35×**.
3. **The gain depends on how similar the two models are.** At 600 responses:
   - Fusion, two near-identical merges: **2.6×**.
   - Qwen sizes: 1.9×.
   - DeepSeek sizes and R1 variant: 1.3× each. A gap of 24–28 pp forces the models to disagree on at least that fraction of questions.

   Pairing helps most when the gap is small, which is exactly when deciding which model is better is hard.
4. **Stratification adds only 0–5% beyond pairing.** Historical disagreement between *random* models is only a proxy for where a *specific* pair disagrees.
5. **Plain paired sampling beats or ties FAQ in every pair.**
   - FAQ is built for one model. When the gap is formed from two independent FAQ runs, their noise adds up, and the correlation between A and B is never used.
   - This is the main limitation of the base method that this direction exposes.
6. **Open check:** FAQ's mean estimate on R1 variant is −26.67 against a truth of −27.52. That is about 3 SEs of the mean, so it may be real bias. One possible reason is that the "abliterated" model lies outside what the factor model learned.
7. **Width scales as 1/√n.** Tripling the budget shrinks every width by about √3.

## One single run (seed 1)

What a single real evaluation looks like ([single_run.py](single_run.py), output in [single_run_results.csv](single_run_results.csv)). At 600 responses:

| Pair | True gap | Independent | Paired | Stratified | FAQ |
|---|---|---|---|---|---|
| Fusion | +10.00 | +23.33 [+15.6, +31.0] ❌ | +11.67 [+6.2, +17.1] | +9.77 [+4.7, +14.8] | +10.76 [+4.4, +17.1] |
| R1 variant | −27.52 | −29.67 [−36.7, −22.6] | −23.67 [−29.9, −17.5] | −23.21 [−29.2, −17.2] | −30.57 [−36.8, −24.3] |
| DeepSeek sizes | +23.65 | +26.00 [+18.8, +33.2] | +24.33 [+17.8, +30.9] | +27.42 [+21.4, +33.5] | +21.30 [+13.9, +28.7] |
| Qwen sizes | +13.45 | +15.00 [+7.3, +22.7] | +13.00 [+7.3, +18.7] | +10.40 [+5.0, +15.8] | +16.82 [+11.9, +21.8] |

**Misses:** across all 40 single-run intervals, 2 missed the truth. That matches the 1-in-20 rate a 95% interval should have. A single run cannot rank methods; the repetitions above are what do that.

**What this means at 200 responses:**
- At 200 responses the Independent intervals for Fusion and Qwen include 0, so the naive method cannot even say that B is better.
- Paired intervals at the same budget exclude 0 on average.

## Extra experiment: Qwen generations ([qwen_example.py](qwen_example.py))

This compares Qwen2-7B-Instruct with Qwen2.5-7B-Instruct, with a true gap of +4.40 pp.
- Both models are in M1, so they are removed from the history first (leave-two-out).
- Mean width at 600 responses: Paired 10.4, Stratified 9.9.

Results are in [qwen_results.csv](qwen_results.csv).

## Caveats

- Four hand-picked pairs is a small sample, and there is no claim about other model families or unseen questions.
- FAQ is compared at a single budget, with 128 repetitions.
- Coverage is empirical. It is not a finite-sample guarantee.
- The intervals are Wald (normal-approximation) intervals with no clipping.

## Next steps

- **Paired FAQ:** run FAQ's sampling and estimation directly on the per-question difference d_i, instead of running it twice and subtracting.
- **More pairs:** many pairs chosen systematically from M2, and FAQ at more budgets.
- **Anytime-valid confidence sequences:** these would allow early stopping when deciding whether B is better than A.

## Files and how to run

| File | Purpose |
|---|---|
| `paired_evaluation.py` | Main experiment. Writes `paired_results.csv` and `paired_results.png` (seed 29401) |
| `qwen_example.py` | Qwen2 vs Qwen2.5 leave-two-out experiment. Writes `qwen_results.csv` |
| `single_run.py [seed]` | One run of every method. Writes `single_run_results.csv` |
| `experiment_notes.txt` | Original methodological notes |

**Inputs:** the scripts read these from this folder. They are git-ignored local copies:
- `M1.csv`, `M2.csv` (unzip from `../data/processed/mmlu-pro.zip`; they exceed GitHub's 100 MB limit)
- `faq_U.pt`, `faq_V.pt` (copy from `../factor_models/final/mmlu-pro/{U,V}_nfobs=None_p=1.0.pt`)
- `faq_settings.csv` (copy of `../logs/val/best_settings.csv`)

**Requirements:** NumPy, Matplotlib and CPU PyTorch ≥ 2.1. FAQ dominates the runtime of `paired_evaluation.py`. To set up an environment, run `conda env create -f ../environment.yml` or `pip install -r ../requirements.txt`.
