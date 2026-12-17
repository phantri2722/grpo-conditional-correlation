"""
Export per-prompt verdict counts, so the decomposition, Figures 1-2 and the
normalisation ablation can be rerun without the 700 MB rollout corpus.

One row per prompt (group of k = 8 completions), in corpus order (the order
the analysis scripts read, so their bootstrap intervals come out identical).
No completion text is included.

Columns
  group_id, prompt_id, source   identifiers from Xin's prompt pool
  reference     the paper's per-group reference: flex if flex parses all 8
                completions, else loose
  a_paper       completions the paper's reference accepts
  x_paper       errors 1[strict != reference] under the paper's indicator
  a_loose       completions LOOSE accepts
  x_loose       errors 1[strict != loose] (fixed LOOSE reference)
  x_<side>_<rules>   errors after adding the normalisation rules to STRICT,
                on the gold side, the prediction side or both, with the
                paper's reference held fixed (normalisation_ablation.py);
                <rules> is the subset joined by "+" in the order
                trailing_period, spaces, commas, left_right, dollar, dfrac,
                "none" for the empty set and "all" for all six

Usage:
  python src/export_counts.py --verdicts outputs/verdicts_full \
      --rollouts data/grpo_groups --out results/prompt_counts.csv.gz
"""

import argparse
import csv
import gzip
import itertools

from normalisation_ablation import RULES, error_counts, load


def config_name(side, S):
    if not S:
        rules = "none"
    elif len(S) == len(RULES):
        rules = "all"
    else:
        rules = "+".join(r for r in RULES if r in S)
    return f"x_{side}_{rules}"


def configs():
    """The 78 configurations normalisation_ablation.py evaluates, in its order."""
    out = [("both", frozenset(S)) for m in range(len(RULES) + 1)
           for S in itertools.combinations(RULES, m)]
    for side in ("gold", "pred"):
        out += [(side, frozenset([r])) for r in RULES] + [(side, frozenset(RULES))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    groups = load(args.verdicts, args.rollouts)
    cols = configs()
    X = [error_counts(groups, tuple(r for r in RULES if r in S), side)[0] for side, S in cols]

    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "prompt_id", "source", "reference",
                    "a_paper", "x_paper", "a_loose", "x_loose"]
                   + [config_name(side, S) for side, S in cols])
        for n, g in enumerate(groups):
            a_p = sum(g["R"])
            x_p = sum(r != s for r, s in zip(g["R"], g["strict"]))
            a_l = sum(g["loose"])
            x_l = sum(l != s for l, s in zip(g["loose"], g["strict"]))
            # STRICT never accepts what either reference rejects, and the
            # ablation with no rules is STRICT itself
            assert all(s <= r for r, s in zip(g["R"], g["strict"]))
            assert all(s <= l for l, s in zip(g["loose"], g["strict"]))
            assert X[0][n] == x_p, f"{g['group_id']}: ablation baseline != strict errors"
            w.writerow([g["group_id"], g["prompt_id"], g["source"], g["ref"],
                        a_p, x_p, a_l, x_l] + [int(x[n]) for x in X])
    print(f"wrote {len(groups)} rows, {8 + len(cols)} columns to {args.out}")


if __name__ == "__main__":
    main()
