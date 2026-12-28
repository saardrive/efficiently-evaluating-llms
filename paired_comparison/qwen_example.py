"""Evaluate the original Qwen generation comparison using leave-two-out history."""
import csv

import numpy as np

from paired_evaluation import BUDGETS, ROOT, SEED, allocate, record, sample_stats


def main():
    a, b = "Qwen__Qwen2-7B-Instruct", "Qwen__Qwen2.5-7B-Instruct"
    counts = np.zeros(12032)
    models = {}
    historical = 0
    with (ROOT / "M1.csv").open() as f:
        rows = csv.reader(f)
        assert next(rows)[3:] == list(map(str, range(len(counts))))
        for row in rows:
            scores = np.asarray(row[3:], dtype=float)
            if row[0] in (a, b):
                models[row[0]] = scores
            else:
                historical += 1
                counts += scores
    p = counts / historical
    disagreement = 2 * p * (1-p) * historical / (historical-1)
    strata = np.array_split(np.argsort(disagreement, kind="stable"), 8)
    weights = np.array([len(g) * np.sqrt(disagreement[g].mean()) for g in strata])
    diff = models[b] - models[a]
    rng = np.random.default_rng(SEED)
    results = []
    for n in BUDGETS:
        avg, var = sample_stats(rng, diff, n, 2000)
        record(results, "Qwen generations", a, b, n, "Paired uniform", diff.mean(), avg, var)
        avg, var = np.zeros(2000), np.zeros(2000)
        for group, k in zip(strata, allocate(n, weights / weights.sum())):
            mean, variance = sample_stats(rng, diff[group], k, 2000)
            share = len(group) / len(diff)
            avg += share * mean
            var += share**2 * variance
        record(results, "Qwen generations", a, b, n, "Paired stratified", diff.mean(), avg, var)
    with (ROOT / "qwen_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
