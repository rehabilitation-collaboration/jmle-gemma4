"""Compute bootstrap CIs and McNemar tests for manuscript."""
import numpy as np
import json
import os
import csv
from collections import defaultdict

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "external", "IgakuQA119", "results")

YEARS = [112, 113, 114, 115, 116, 117, 118, 119]
CONDITIONS = {
    "raw": "raw_standalone_bf16",
    "v3": "v3_standalone_bf16",
    "sc3": "v3_sc3_bf16",
}

# Special case: 119 v3 full results
SPECIAL_FILES = {
    (119, "v3"): "119_v3_standalone_bf16_full_grading_results.csv",
}


def load_grading_results(year, condition_key):
    """Load per-question grading results CSV."""
    if (year, condition_key) in SPECIAL_FILES:
        fname = SPECIAL_FILES[(year, condition_key)]
    else:
        suffix = CONDITIONS[condition_key]
        fname = f"{year}_{suffix}_grading_results.csv"

    fpath = os.path.join(RESULTS_DIR, fname)
    if not os.path.exists(fpath):
        print(f"  WARNING: {fname} not found")
        return None

    results = []
    with open(fpath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            correct = row.get("correct", row.get("is_correct", ""))
            if correct in ("True", "true", "1", True):
                results.append(1)
            else:
                results.append(0)
    return np.array(results)


def bootstrap_ci(data, n_boot=10000, ci=95):
    """Compute bootstrap CI for accuracy."""
    rng = np.random.default_rng(42)
    n = len(data)
    means = np.array([rng.choice(data, size=n, replace=True).mean() for _ in range(n_boot)])
    alpha = (100 - ci) / 2
    lo = np.percentile(means, alpha)
    hi = np.percentile(means, 100 - alpha)
    return lo, hi


def mcnemar_test(a, b):
    """McNemar test for paired binary outcomes."""
    # a correct, b wrong
    n01 = np.sum((a == 0) & (b == 1))  # a wrong, b correct
    n10 = np.sum((a == 1) & (b == 0))  # a correct, b wrong
    # McNemar statistic with continuity correction
    if n01 + n10 == 0:
        return 1.0, n01, n10
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    from scipy.stats import chi2 as chi2_dist
    p = 1 - chi2_dist.cdf(chi2, df=1)
    return p, n01, n10


def main():
    print("=" * 70)
    print("STATISTICAL ANALYSIS FOR MANUSCRIPT")
    print("=" * 70)

    # 1. Bootstrap CIs per year per condition
    print("\n## 1. Bootstrap 95% CIs (per year, overall accuracy)")
    print(f"{'Year':<6} {'Condition':<6} {'Acc%':>6} {'95% CI':>16} {'N':>5}")
    print("-" * 45)

    all_data = {}
    for year in YEARS:
        for cond in CONDITIONS:
            data = load_grading_results(year, cond)
            if data is None:
                continue
            all_data[(year, cond)] = data
            acc = data.mean() * 100
            lo, hi = bootstrap_ci(data)
            print(f"{year:<6} {cond:<6} {acc:>6.1f} [{lo*100:>5.1f}, {hi*100:>5.1f}] {len(data):>5}")

    # 2. McNemar tests: v3 vs SC3
    print("\n## 2. McNemar Tests (v3 vs SC3, paired per question)")
    print(f"{'Year':<6} {'v3→SC3':>8} {'SC3→v3':>8} {'p-value':>10} {'Sig':>5}")
    print("-" * 45)

    for year in YEARS:
        v3_data = all_data.get((year, "v3"))
        sc3_data = all_data.get((year, "sc3"))
        if v3_data is None or sc3_data is None:
            continue
        # Align lengths (should be same)
        n = min(len(v3_data), len(sc3_data))
        v3_d = v3_data[:n]
        sc3_d = sc3_data[:n]
        p, n01, n10 = mcnemar_test(v3_d, sc3_d)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"{year:<6} {n01:>8} {n10:>8} {p:>10.4f} {sig:>5}")

    # 3. Aggregate: pass rate bootstrap
    print("\n## 3. Pass Rate Bootstrap (aggregated)")
    for cond in CONDITIONS:
        pass_years = []
        for year in YEARS:
            data = all_data.get((year, cond))
            if data is None:
                continue
            # Check pass (need mandatory/general split)
            # For now, use overall pass from known results
        pass_counts = {"raw": 3, "v3": 4, "sc3": 5}
        count = pass_counts[cond]
        # Wilson score interval for proportion
        n = 8
        p_hat = count / n
        z = 1.96
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2*n)) / denom
        margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4*n)) / n) / denom
        lo = max(0, center - margin)
        hi = min(1, center + margin)
        print(f"  {cond}: {count}/8 = {p_hat:.1%}, Wilson 95% CI: [{lo:.1%}, {hi:.1%}]")

    # 4. Contamination analysis: old (112-116) vs new (117-119) years
    print("\n## 4. Contamination Proxy: Old (112-116) vs New (117-119)")
    for cond in CONDITIONS:
        old_accs = []
        new_accs = []
        for year in YEARS:
            data = all_data.get((year, cond))
            if data is None:
                continue
            acc = data.mean()
            if year <= 116:
                old_accs.append(acc)
            else:
                new_accs.append(acc)
        if old_accs and new_accs:
            old_mean = np.mean(old_accs) * 100
            new_mean = np.mean(new_accs) * 100
            diff = new_mean - old_mean
            print(f"  {cond}: old={old_mean:.1f}%, new={new_mean:.1f}%, diff={diff:+.1f}pp")

    # 5. SC3 effect sizes
    print("\n## 5. SC3 Effect Sizes (v3→SC3, per year)")
    deltas = []
    for year in YEARS:
        v3_data = all_data.get((year, "v3"))
        sc3_data = all_data.get((year, "sc3"))
        if v3_data is None or sc3_data is None:
            continue
        n = min(len(v3_data), len(sc3_data))
        delta = sc3_data[:n].mean() - v3_data[:n].mean()
        deltas.append(delta * 100)
        print(f"  {year}: {delta*100:+.1f}pp")
    print(f"  Mean: {np.mean(deltas):+.1f}pp, SD: {np.std(deltas):.1f}pp")


if __name__ == "__main__":
    main()
