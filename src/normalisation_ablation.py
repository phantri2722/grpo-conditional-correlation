"""
Which normalisation rules cause the paper's verifier-error correlation?

The paper's error is e = 1[STRICT != reference], with reference = FLEX if FLEX
parses all 8 completions of the group, else LOOSE (pilot_gate.py). LOOSE is
STRICT plus six string rules. We add those rules to STRICT one subset at a
time, keep the reference fixed, and recompute the error rate and the pooled ICC.

Rules (applied in LOOSE's own order, so all six together reproduce LOOSE):
  trailing_period  rstrip(".")
  spaces           remove " "
  commas           remove ","
  left_right       remove "\\left" and "\\right"
  dollar           remove "$"
  dfrac            "\\dfrac", "\\tfrac" -> "\\frac"

Each rule is applied to the gold answer only, the completion only, or both.
For "both", all 64 subsets are evaluated and each rule's Shapley value is its
average marginal reduction in rho (and in the error rate) over all orderings,
so the values add up exactly to rho(STRICT) - rho(all rules).
rho is the moment estimate Var(pi) / (mu (1 - mu)) with
Var(pi) = E[x(x-1)]/(k(k-1)) - mu^2 and mu = E[x]/k, which equals the paper's
one-way ANOVA ICC for k = 8 (see decompose_difficulty.py).

Usage:
  python src/normalisation_ablation.py --verdicts outputs/verdicts_full \
      --rollouts data/grpo_groups --out results/normalisation_ablation.json
  python src/normalisation_ablation.py --counts results/prompt_counts.csv.gz --out ...
      (same rho, error-rate and Shapley results from the published count table;
       prevalence, residual pairs and false-acceptance counts need the text)
"""

import argparse
import glob
import itertools
import json
import os
from collections import Counter, defaultdict
from math import factorial

import numpy as np

K = 8
RULES = ["trailing_period", "spaces", "commas", "left_right", "dollar", "dfrac"]


def normalise(s, rules):
    s = (s or "").strip()
    if "trailing_period" in rules:
        s = s.rstrip(".")
    if "spaces" in rules:
        s = s.replace(" ", "")
    if "commas" in rules:
        s = s.replace(",", "")
    if "left_right" in rules:
        s = s.replace("\\left", "").replace("\\right", "")
    if "dollar" in rules:
        s = s.replace("$", "")
    if "dfrac" in rules:
        s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return s


def load(verdict_dir, rollout_dir):
    ref = {}
    loose = {}
    by_group = defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(verdict_dir, "*_verdicts.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                by_group[r["group_id"]].append(r)
    for gid, rows in by_group.items():
        rows.sort(key=lambda r: r["cid"])
        assert [r["cid"] for r in rows] == list(range(8)), f"verdict group {gid}: bad cids"
        name = "flex" if all(r["verdicts"]["flex"] is not None for r in rows) else "loose"
        ref[gid] = (name, [r["verdicts"][name] for r in rows])
        loose[gid] = ([r["verdicts"]["loose"] for r in rows], [r["verdicts"]["strict"] for r in rows])
    groups, seen = [], []
    for fp in sorted(glob.glob(os.path.join(rollout_dir, "*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                comps = sorted(g["completions"], key=lambda c: c["cid"])
                assert [c["cid"] for c in comps] == list(range(8)), f"rollout group {g['group_id']}: bad cids"
                seen.append(g["group_id"])
                name, R = ref[g["group_id"]]
                groups.append({"gold": g["gt_answer"], "preds": [c["raw_answer"] for c in comps],
                               "R": R, "ref": name, "loose": loose[g["group_id"]][0],
                               "strict": loose[g["group_id"]][1], "source": g["source"],
                               "group_id": g["group_id"], "prompt_id": g.get("prompt_id", "")})
    # every verdict group has exactly one rollout group and vice versa
    assert sorted(seen) == sorted(ref), "verdict and rollout group sets differ"
    return groups


def error_counts(groups, rules, side):
    """Per-group error count x and count of new false acceptances (S'=1, R=0)."""
    g_rules = rules if side in ("gold", "both") else ()
    p_rules = rules if side in ("pred", "both") else ()
    x = np.empty(len(groups), dtype=np.int64)
    fp = 0
    for n, g in enumerate(groups):
        gold = normalise(g["gold"], g_rules)
        e = 0
        assert len(g["preds"]) == len(g["R"]), "predictions and verdicts differ in length"
        for pred, r in zip(g["preds"], g["R"]):
            s = int(normalise(pred, p_rules) == gold)
            e += s != r
            fp += s == 1 and r == 0
        x[n] = e
    return x, fp


def rho_mu(X, w=None):
    """X: groups x configs error counts; w: group weights. Returns rho, mu, Var(pi)."""
    if w is None:
        w = np.ones(X.shape[0])
    W = w.sum()
    mu = (w @ X) / (K * W)
    e2 = (w @ (X * (X - 1))) / (K * (K - 1) * W)
    var = e2 - mu ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(mu > 0, var / (mu * (1 - mu)), np.nan)
    return rho, mu, var


def shapley(values):
    """values: dict frozenset(rules) -> v. Returns Shapley value of each rule."""
    n = len(RULES)
    out = {}
    for r in RULES:
        others = [o for o in RULES if o != r]
        tot = 0.0
        for m in range(n):
            wgt = factorial(m) * factorial(n - m - 1) / factorial(n)
            for S in itertools.combinations(others, m):
                S = frozenset(S)
                tot += wgt * (values[S | {r}] - values[S])
        out[r] = tot
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts")
    ap.add_argument("--rollouts")
    ap.add_argument("--counts", help="per-prompt count table instead of --verdicts/--rollouts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    all_rules = tuple(RULES)
    subsets = [frozenset(S) for m in range(len(RULES) + 1)
               for S in itertools.combinations(RULES, m)]
    cols, X_cols, fps = [], [], {}
    if args.counts:
        import csv
        import gzip
        from export_counts import config_name, configs
        cols = configs()
        with gzip.open(args.counts, "rt", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        X = np.array([[int(r[config_name(side, S)]) for side, S in cols] for r in rows],
                     dtype=np.int64)
        N = len(rows)
    else:
        groups = load(args.verdicts, args.rollouts)
        N = len(groups)
        # sanity: no rules == STRICT error, all rules on both sides == LOOSE verdict
        mism = sum(int(normalise(p, all_rules) == normalise(g["gold"], all_rules)) != l
                   for g in groups for p, l in zip(g["preds"], g["loose"]))
        assert mism == 0, f"all-rules STRICT differs from LOOSE on {mism} completions"
        for S in subsets:
            x, fp = error_counts(groups, tuple(r for r in RULES if r in S), "both")
            cols.append(("both", S)); X_cols.append(x); fps[("both", S)] = fp
        for side in ("gold", "pred"):
            for S in [frozenset([r]) for r in RULES] + [frozenset(RULES)]:
                x, fp = error_counts(groups, tuple(r for r in RULES if r in S), side)
                cols.append((side, S)); X_cols.append(x); fps[(side, S)] = fp
        X = np.column_stack(X_cols)
    idx = {c: i for i, c in enumerate(cols)}

    def table(rho, mu, var):
        both = {S: (rho[idx[("both", S)]], mu[idx[("both", S)]], var[idx[("both", S)]])
                for S in subsets}
        base = both[frozenset()]
        sh_rho = shapley({S: base[0] - both[S][0] for S in subsets})
        sh_mu = shapley({S: base[1] - both[S][1] for S in subsets})
        sh_var = shapley({S: base[2] - both[S][2] for S in subsets})
        return both, sh_rho, sh_mu, sh_var

    rho, mu, var = rho_mu(X)
    both, sh_rho, sh_mu, sh_var = table(rho, mu, var)

    rng = np.random.default_rng(args.seed)
    boot_rho, boot_mu, boot_var, boot_final = defaultdict(list), defaultdict(list), defaultdict(list), []
    for _ in range(args.n_boot):
        w = rng.multinomial(N, np.full(N, 1 / N)).astype(float)
        br, bm, bv = rho_mu(X, w)
        _, s_r, s_m, s_v = table(br, bm, bv)
        for r in RULES:
            boot_rho[r].append(s_r[r]); boot_mu[r].append(s_m[r]); boot_var[r].append(s_v[r] / bv[idx[("both", frozenset())]])
        boot_final.append(br[idx[("both", frozenset(RULES))]])
    ci = lambda v: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]

    base_rho, base_mu, base_var = both[frozenset()]
    final_rho, final_mu, final_var = both[frozenset(RULES)]
    report = {
        "n_groups": N,
        "baseline_strict": {"rho": round(float(base_rho), 4), "error_rate": round(float(base_mu), 5),
                        "var_pi": round(float(base_var), 6)},
        "all_rules_both_sides": {"rho": round(float(final_rho), 4), "rho_ci95": ci(boot_final),
                                 "error_rate": round(float(final_mu), 5),
                                 "var_pi": round(float(final_var), 6),
                                 "var_pi_share_removed": round(float(1 - final_var / base_var), 4),
                                 "note": "STRICT with all six rules equals LOOSE; remaining errors are FLEX-only equivalences in FLEX-reference groups"},
        "shapley_both_sides": {
            r: {"rho_reduction": round(sh_rho[r], 4), "rho_reduction_ci95": ci(boot_rho[r]),
                "share_of_baseline_rho": round(sh_rho[r] / base_rho, 4),
                "error_rate_reduction": round(sh_mu[r], 5), "error_rate_ci95": ci(boot_mu[r]),
                "share_of_baseline_errors": round(sh_mu[r] / base_mu, 4),
                "share_of_baseline_var_pi": round(sh_var[r] / base_var, 4),
                "var_pi_share_ci95": ci(boot_var[r])}
            for r in sorted(RULES, key=lambda r: -sh_var[r])},
        "spaces_and_dfrac_only": {
            "rho": round(float(both[frozenset({"spaces", "dfrac"})][0]), 4),
            "error_share_removed": round(float(1 - both[frozenset({"spaces", "dfrac"})][1] / base_mu), 4),
            "var_pi_share_removed": round(float(1 - both[frozenset({"spaces", "dfrac"})][2] / base_var), 4),
            "note": "the two dominant rules applied together, both sides, without the other four"},
        "single_rule": {},
    }
    if not args.counts:
        report["new_false_acceptances"] = {f"{side}:{'+'.join(sorted(S)) or 'none'}": fps[(side, S)]
                                           for side, S in cols if fps[(side, S)] > 0}
    for r in RULES + ["ALL"]:
        S = frozenset(RULES) if r == "ALL" else frozenset([r])
        report["single_rule"][r] = {
            side: {"rho": round(float(rho[idx[(side, S)]]), 4),
                   "error_rate": round(float(mu[idx[(side, S)]]), 5),
                   "var_pi_share_of_baseline": round(float(var[idx[(side, S)]] / base_var), 4)}
            for side in ("gold", "pred", "both")}

    if args.counts:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        return

    # prevalence: how often each rule changes the gold string vs an accepted completion
    prev = {}
    for r in RULES:
        gold_changed = sum(normalise(g["gold"], (r,)) != normalise(g["gold"], ()) for g in groups)
        acc = [(p) for g in groups for p, a in zip(g["preds"], g["R"]) if a == 1]
        pred_changed = sum(normalise(p, (r,)) != normalise(p, ()) for p in acc)
        prev[r] = {"gold_strings_changed": round(gold_changed / N, 4),
                   "accepted_completions_changed": round(pred_changed / len(acc), 4)}
    report["prevalence"] = prev

    # what is left after all six rules: (gold, accepted answer) pairs still rejected
    resid = Counter()
    resid_groups = 0
    for g in groups:
        gold = normalise(g["gold"], all_rules)
        bad = [p for p, r in zip(g["preds"], g["R"]) if r == 1 and normalise(p, all_rules) != gold]
        resid_groups += bool(bad)
        for p in bad:
            resid[(g["gold"], p.strip())] += 1
    report["residual_after_all_rules"] = {
        "groups_with_errors": resid_groups,
        "top_pairs": [{"gold": a, "answer": b, "count": c} for (a, b), c in resid.most_common(25)]}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
