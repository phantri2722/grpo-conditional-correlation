"""
Write the pgfplots data files used by report/main.tex.

  report/figures/decomposition.dat   contribution to rho by subset (Fig. 1)
  report/figures/fail_by_solve.dat   pooled format failure by solve count (Fig. 2)

Usage:
  python src/report_figures.py --verdicts outputs/verdicts_full \
      --decomposition results/difficulty_decomposition.json --out_dir report/figures
  python src/report_figures.py --counts results/prompt_counts.csv.gz \
      --decomposition results/difficulty_decomposition.json --out_dir report/figures
"""

import argparse
import csv
import glob
import gzip
import json
import os
from collections import defaultdict

import numpy as np

K = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts")
    ap.add_argument("--counts", help="per-prompt count table instead of --verdicts")
    ap.add_argument("--decomposition", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = json.load(open(args.decomposition, encoding="utf-8"))
    rows = [("Pooled", d["pooled"]),
            ("DeepMath", d["by_source"]["deepmath"]),
            ("GSM8K", d["by_source"]["gsm8k"]),
            ("MATH", d["by_source"]["math"]),
            ("FLEX ref.", d["by_reference"]["flex"]),
            ("LOOSE ref.", d["by_reference"]["loose"])]
    with open(os.path.join(args.out_dir, "decomposition.dat"), "w", encoding="utf-8") as f:
        f.write("subset difficulty format total\n")
        for name, b in rows:
            f.write("{%s} %.4f %.4f %.4f\n" % (
                name, b["rho_explained_by_solve_rate"]["est"],
                b["rho_format_at_given_difficulty"]["est"], b["rho_total"]["est"]))

    counts = []                                   # (a, x) per group, corpus order
    if args.counts:
        with gzip.open(args.counts, "rt", encoding="utf-8", newline="") as fh:
            counts = [(int(r["a_paper"]), int(r["x_paper"])) for r in csv.DictReader(fh)]
    else:
        groups = defaultdict(list)
        for fp in sorted(glob.glob(os.path.join(args.verdicts, "*_verdicts.jsonl"))):
            with open(fp, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    groups[r["group_id"]].append(r["verdicts"])
        for vs in groups.values():
            ref = "flex" if all(v["flex"] is not None for v in vs) else "loose"
            counts.append((sum(v[ref] for v in vs), sum(v[ref] != v["strict"] for v in vs)))
    by_a = defaultdict(list)
    for a, x in counts:
        if a > 0:
            by_a[a].append(x)
    rng = np.random.default_rng(args.seed)
    with open(os.path.join(args.out_dir, "fail_by_solve.dat"), "w", encoding="utf-8") as f:
        f.write("a rate lo hi groups\n")
        for a in range(1, K + 1):
            xs = np.array(by_a[a])
            rate = xs.sum() / (a * len(xs))
            boot = rng.choice(xs, size=(args.n_boot, len(xs))).sum(1) / (a * len(xs))
            lo, hi = np.quantile(boot, [0.025, 0.975])
            f.write("%d %.4f %.4f %.4f %d\n" % (a, rate, lo, hi, len(xs)))
    print(open(os.path.join(args.out_dir, "decomposition.dat")).read())
    print(open(os.path.join(args.out_dir, "fail_by_solve.dat")).read())


if __name__ == "__main__":
    main()
