"""Run every method once (one real draw of questions) per pair, to show what a single evaluation looks like."""
import csv
import sys

import torch  # imported before NumPy: avoids a DLL clash on some Windows conda envs
import numpy as np

from paired_evaluation import BUDGETS, PAIRS, ROOT, Z, allocate, faq, load_data

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1


def srs(rng, values, n):
    """Simple random sample of n questions without replacement: mean and variance of the mean."""
    x = values[rng.choice(len(values), n, replace=False)]
    return x.mean(), (1 - n / len(values)) * x.var(ddof=1) / n


def main():
    test, strata, weights = load_data()
    rng = np.random.default_rng(SEED)
    rows = []

    def add(label, n, method, truth, estimate, variance):
        radius = Z * np.sqrt(variance)
        rows.append(dict(pair=label, responses=2*n, method=method, true_gap_pp=100*truth,
                         estimate_pp=100*estimate, lower_pp=100*(estimate-radius),
                         upper_pp=100*(estimate+radius), covers=abs(estimate-truth) <= radius))

    for label, a, b in PAIRS:
        left, right = test[a], test[b]
        diff = right - left
        for n in BUDGETS:
            x, vx = srs(rng, left, n)
            y, vy = srs(rng, right, n)
            add(label, n, "Independent uniform", diff.mean(), y - x, vx + vy)
            add(label, n, "Paired uniform", diff.mean(), *srs(rng, diff, n))
            estimate, variance = 0., 0.
            for group, size in zip(strata, allocate(n, weights)):
                share = len(group) / len(diff)
                avg, var = srs(rng, diff[group], size)
                estimate += share * avg
                variance += share**2 * var
            add(label, n, "Paired stratified", diff.mean(), estimate, variance)

    # Independent FAQ at the authors' 2.5% budget only, as in paired_evaluation.py.
    with (ROOT / "faq_settings.csv").open() as f:
        settings = next(s for s in csv.DictReader(f) if s["dataset"] == "mmlu-pro"
                        and not s["n_full_obs"] and float(s["mcar_obs_prob"]) == 1
                        and float(s["prop_budget"]) == .025)
    params = [float(settings[k]) for k in ("beta0", "rho", "gamma", "tau")]
    factors = [torch.load(ROOT / f"faq_{name}.pt", map_location="cpu", weights_only=True)
               for name in ("U", "V")]
    generator = torch.Generator().manual_seed(SEED)
    for label, a, b in PAIRS:
        batch = torch.tensor(np.stack([test[a], test[b]]), dtype=torch.float32)
        (ea, eb), (va, vb) = faq(batch, 300, params, factors, generator)
        add(label, 300, "Independent FAQ", (test[b]-test[a]).mean(), eb - ea, va + vb)

    with (ROOT / "single_run_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['pair']:15s} {r['responses']:5d} {r['method']:20s} truth {r['true_gap_pp']:+6.2f}  "
              f"estimate {r['estimate_pp']:+6.2f}  CI [{r['lower_pp']:+6.1f}, {r['upper_pp']:+6.1f}]  "
              f"{'covers' if r['covers'] else 'MISSES'}")


if __name__ == "__main__":
    main()
