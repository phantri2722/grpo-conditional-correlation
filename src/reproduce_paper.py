"""
Reproduce Xin (2026) Tables 1-3 on our own 1.5B rollout corpus.

Input: per-completion verdict files written by rule_verify.py
(outputs/verdicts_full/*_verdicts.jsonl), streamed so the 700 MB rollout
corpus never has to be held in memory.

The error indicator, modal-category rule, ICC estimator and bootstrap are the
author's own, taken unchanged from pilot_gate.py:
  e_i = 1[strict != flex]  if flex parses every completion in the group
        1[strict != loose] otherwise (for the whole group)
Table 3 reports two conventions for an inapplicable numeric/flex verdict
(None): fall back to the loose verdict (matches the paper's mean rewards),
and None -> reward 0.

Usage:
  python src/reproduce_paper.py --verdicts outputs/verdicts_full \
      --rollouts data/grpo_groups --out results/reproduction.json
"""

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

from pilot_gate import bootstrap_icc, icc_binary

VERIFIERS = ("strict", "loose", "numeric", "flex")
PAPER_CATS = ("degree_percent", "latex_text_unit", "trailing_whitespace",
              "small_numeric", "large_numeric", "latex_frac",
              "interval_or_tuple", "latex_sqrt", "symbolic_other")


def load_groups(verdict_dir):
    groups = {}
    for fp in sorted(glob.glob(os.path.join(verdict_dir, "*_verdicts.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                groups.setdefault(r["group_id"], []).append(r)
    for rows in groups.values():
        rows.sort(key=lambda r: r["cid"])
    return groups


def load_sources(rollout_dir):
    src = {}
    for fp in sorted(glob.glob(os.path.join(rollout_dir, "*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                # source sits before the long completion text; avoid full parse cost
                g = json.loads(line)
                src[g["group_id"]] = g["source"]
    return src


def error_indicator(rows):
    """pilot_gate.py lines 358-365, verbatim logic."""
    strict = [r["verdicts"]["strict"] for r in rows]
    loose = [r["verdicts"]["loose"] for r in rows]
    flex = [r["verdicts"]["flex"] for r in rows]
    if all(fx is not None for fx in flex):
        return [int(s != fx) for s, fx in zip(strict, flex)], "flex"
    return [int(s != l) for s, l in zip(strict, loose)], "loose_fallback"


def icc_block(errs, n_boot, seed):
    icc, n_eff, k_bar = icc_binary(errs)
    lo, hi = bootstrap_icc(errs, n_boot, seed) if icc is not None else (None, None)
    n = sum(map(len, errs))
    return {
        "n_groups": len(errs),
        "error_rate": round(sum(map(sum, errs)) / n, 5) if n else None,
        "icc": None if icc is None else round(icc, 4),
        "ci95": None if lo is None else [round(lo, 4), round(hi, 4)],
        "kish_n_eff": None if n_eff is None else round(n_eff, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    groups = load_groups(args.verdicts)
    sources = load_sources(args.rollouts)
    k = 8
    assert all(len(r) == k for r in groups.values()), "non-k=8 group found"

    errs, by_cat, by_src, by_ref = [], defaultdict(list), defaultdict(list), defaultdict(list)
    direction = Counter()
    mixed_loose = 0
    rewards = {(v, c): [] for v in VERIFIERS for c in ("fallback_loose", "none_as_0")}
    for gid, rows in groups.items():
        e, ref = error_indicator(rows)
        errs.append(e)
        by_ref[ref].append(e)
        by_src[sources[gid]].append(e)
        modal = Counter(r["primary_cat"] for r in rows).most_common(1)[0][0]
        by_cat[modal].append(e)
        for r in rows:
            s = r["verdicts"]["strict"]
            other = r["verdicts"]["flex"] if ref == "flex" else r["verdicts"]["loose"]
            if s != other:
                direction[f"strict={s},{ref}={other}"] += 1
        lr = [r["verdicts"]["loose"] for r in rows]
        mixed_loose += int(0 < sum(lr) < k)
        for v in VERIFIERS:
            vd = [r["verdicts"] for r in rows]
            rewards[(v, "fallback_loose")].append(
                [x[v] if x[v] is not None else x["loose"] for x in vd])
            rewards[(v, "none_as_0")].append([x[v] or 0 for x in vd])

    n = len(errs)
    report = {
        "n_groups": n,
        "n_completions": n * k,
        "error_indicator": "pilot_gate.py: strict!=flex if flex parses all k, else strict!=loose",
        "table1_pooled": icc_block(errs, args.n_boot, args.seed),
        "by_reference": {ref: icc_block(e, args.n_boot, args.seed) for ref, e in by_ref.items()},
        "by_source": {s: icc_block(e, args.n_boot, args.seed) for s, e in sorted(by_src.items())},
        "disagreement_direction": dict(direction),
        "gate1_mixed_group_rate_loose": round(mixed_loose / n, 4),
        "table2_by_modal_category": {},
        "table3_degeneracy": {},
    }
    for cat, e in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        if len(e) >= 100:
            report["table2_by_modal_category"][cat] = icc_block(e, args.n_boot, args.seed)
        else:
            report["table2_by_modal_category"][cat] = {"n_groups": len(e), "icc": "n<100"}
    for (v, conv), rs in rewards.items():
        if v in ("strict", "loose") and conv == "none_as_0":
            continue
        p = sum(map(sum, rs)) / (n * k)
        degen = sum(1 for g in rs if sum(g) in (0, k)) / n
        ref = p ** k + (1 - p) ** k
        report["table3_degeneracy"][v if v in ("strict", "loose") else f"{v}[{conv}]"] = {
            "mean_reward": round(p, 4), "observed_degenerate": round(degen, 4),
            "homog_reference": round(ref, 4), "gap": round(degen - ref, 4),
            "ratio": round(degen / ref, 2),
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
