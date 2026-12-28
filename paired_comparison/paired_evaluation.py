"""Reproduce the MMLU-Pro paired evaluation. Run with Python, NumPy, Matplotlib and CPU PyTorch."""
import csv
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
SEED = 29401
Z = NormalDist().inv_cdf(.975)
BUDGETS = (100, 300, 900)  # observations per model
PAIRS = [
    ("Fusion", "huihui-ai__QwQ-32B-Coder-Fusion-7030", "huihui-ai__QwQ-32B-Coder-Fusion-8020"),
    ("R1 variant", "deepseek-ai__DeepSeek-R1-Distill-Qwen-14B", "huihui-ai__DeepSeek-R1-Distill-Qwen-14B-abliterated-v2"),
    ("DeepSeek sizes", "deepseek-ai__DeepSeek-R1-Distill-Qwen-7B", "deepseek-ai__DeepSeek-R1-Distill-Qwen-32B"),
    ("Qwen sizes", "Qwen__Qwen2.5-7B-Instruct-1M", "Qwen__Qwen2.5-14B-Instruct-1M"),
]


def load_data():
    targets = {model for _, a, b in PAIRS for model in (a, b)}
    test = {}
    counts = np.zeros(12032)
    for filename in ("M1.csv", "M2.csv"):
        with (ROOT / filename).open() as f:
            rows = csv.reader(f)
            assert next(rows)[3:] == list(map(str, range(len(counts))))
            for n, row in enumerate(rows, 1):
                if filename == "M1.csv":
                    assert row[0] not in targets
                    counts += np.asarray(row[3:], dtype=float)
                elif row[0] in targets:
                    test[row[0]] = np.asarray(row[3:], dtype=float)
            if filename == "M1.csv":
                p = counts / n
                # Fraction of distinct historical model pairs that disagree on each item.
                disagreement = 2 * p * (1 - p) * n / (n - 1)
    assert targets == set(test)
    strata = np.array_split(np.argsort(disagreement, kind="stable"), 8)
    weights = np.array([len(g) * np.sqrt(disagreement[g].mean()) for g in strata])
    return test, strata, weights / weights.sum()


def allocate(n, weights):
    quotas = weights * n
    sizes = quotas.astype(int)
    sizes[np.argsort(sizes - quotas)[:n - sizes.sum()]] += 1
    assert min(sizes) >= 2 and sizes.sum() == n
    return sizes


def sample_stats(rng, values, n, reps):
    # Exact simulation of counts from a simple random sample without replacement.
    support, counts = np.unique(values, return_counts=True)
    draws = rng.multivariate_hypergeometric(counts, n, size=reps, method="marginals")
    mean = draws @ support / n
    variance = np.maximum(draws @ (support**2) - n * mean**2, 0) / (n - 1)
    return mean, (1 - n / len(values)) * variance / n


def faq(data, n, params, factors, rng):
    """CPU batch of independent FAQ runs, following the authors' faq_final.py."""
    U, V = factors
    beta, rho, gamma, tau = params
    batch, N = len(data), len(V)
    mean = U.mean(0).expand(batch, -1).contiguous()
    cov = torch.cov(U.T).expand(batch, -1, -1).contiguous()
    if rho:
        diag = ((V @ cov[0]) * V).sum(1).expand(batch, -1).contiguous()
    histories = []
    estimates = torch.zeros(batch)
    sum_y_over_q = torch.zeros(batch)
    sum_residual_sq = torch.zeros(batch)
    for t in range(1, n + 1):
        pred = (mean @ V.T).sigmoid()
        w = pred * (1 - pred)
        oracle = w.sqrt()
        oracle /= oracle.sum(1, keepdim=True)
        alpha = max(0, 1 - t / (rho * n)) if rho else 0
        if alpha:
            direction = torch.bmm(cov, (w @ V / N).unsqueeze(2)).squeeze(2)
            active = (w * (direction @ V.T).square() / (1 + w * diag))
            active /= active.sum(1, keepdim=True)
            oracle = (1 - alpha) * oracle + alpha * active
        power = beta * min(t / (gamma * n), 1) if gamma else beta
        score = oracle.pow(power)
        q = (1 - tau) * score / score.sum(1, keepdim=True) + tau / N
        ix = torch.multinomial(q, 1, generator=rng).flatten()
        at = torch.arange(batch), ix
        residual = data[at] - pred[at]
        correction = residual / (N * q[at])
        histories.append(pred.mean(1))
        estimates += histories[-1] + correction
        sum_residual_sq += correction.square()
        sum_y_over_q += data[at] / (N * q[at])
        cv = torch.bmm(cov, V[ix].unsqueeze(2)).squeeze(2)
        denom = 1 + w[at] * (cv * V[ix]).sum(1)
        scale = w[at] / denom
        if alpha:
            diag -= scale[:, None] * (cv @ V.T).square()
        cov -= scale[:, None, None] * (cv.unsqueeze(2) * cv.unsqueeze(1))
        mean += (residual / denom)[:, None] * cv
    v = sum_residual_sq / n - ((sum_y_over_q / n - torch.stack(histories))**2).mean(0)
    return (estimates / n).numpy(), (v.clamp_min(0) / n).numpy()


def record(rows, label, a, b, n, method, truth, estimate, variance):
    radius = Z * np.sqrt(variance)
    error = estimate - truth
    assert np.isfinite(radius).all() and np.isfinite(error).all()
    rows.append(dict(pair=label, model_a=a, model_b=b, responses=2*n, method=method,
                     repeats=len(error), true_gap_pp=100*truth, bias_pp=100*error.mean(),
                     rmse_pp=100*np.sqrt(np.mean(error**2)), width_pp=200*radius.mean(),
                     coverage=np.mean(np.abs(error) <= radius)))


def main():
    test, strata, weights = load_data()
    rng = np.random.default_rng(SEED)
    rows = []
    for label, a, b in PAIRS:
        left, right = test[a], test[b]
        diff = right - left
        for n in BUDGETS:
            reps = 2000
            x, vx = sample_stats(rng, left, n, reps)
            y, vy = sample_stats(rng, right, n, reps)
            methods = {"Independent uniform": (y-x, vx+vy),
                       "Paired uniform": sample_stats(rng, diff, n, reps)}
            estimate, variance = np.zeros(reps), np.zeros(reps)
            for group, size in zip(strata, allocate(n, weights)):
                share = len(group) / len(diff)
                avg, var = sample_stats(rng, diff[group], size, reps)
                estimate += share * avg
                variance += share**2 * var
            methods["Paired stratified"] = estimate, variance
            for method, (avg, var) in methods.items():
                record(rows, label, a, b, n, method, diff.mean(), avg, var)

    # Published settings for the fully observed history, 2.5% budget.
    with (ROOT / "faq_settings.csv").open() as f:
        settings = next(s for s in csv.DictReader(f) if s["dataset"] == "mmlu-pro"
                        and not s["n_full_obs"] and float(s["mcar_obs_prob"]) == 1
                        and float(s["prop_budget"]) == .025)
    params = [float(settings[k]) for k in ("beta0", "rho", "gamma", "tau")]
    factors = [torch.load(ROOT / f"faq_{name}.pt", map_location="cpu", weights_only=True)
               for name in ("U", "V")]
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(SEED)
    for label, a, b in PAIRS:
        draws, variances = [], []
        # Two independent sampling trajectories per pair and repetition.
        batch = torch.tensor(np.stack([test[a], test[b]] * 16), dtype=torch.float32)
        for _ in range(8):
            avg, var = faq(batch, 300, params, factors, generator)
            draws.extend(avg[1::2] - avg[::2])
            variances.extend(var[1::2] + var[::2])
        record(rows, label, a, b, 300, "Independent FAQ", (test[b]-test[a]).mean(),
               np.array(draws), np.array(variances))
        print("Completed", label, flush=True)
    with (ROOT / "paired_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method in dict.fromkeys(r["method"] for r in rows):
        records = [r for r in rows if r["method"] == method]
        budgets = sorted({r["responses"] for r in records})
        for ax, key in zip(axes, ["width_pp", "coverage"]):
            values = [np.mean([r[key] for r in records if r["responses"] == k]) for k in budgets]
            ax.plot(budgets, values, marker="o", label=method)
            ax.set(xlabel="Total model responses", xticks=[200, 600, 1800])
    axes[0].set_ylabel("Mean 95% interval width (percentage points)")
    axes[1].set_ylabel("Empirical coverage")
    axes[1].axhline(.95, color="gray", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8)
    fig.savefig(ROOT / "paired_results.png", dpi=180)


if __name__ == "__main__":
    main()
