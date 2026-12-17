"""
How much of the pooled verifier-error ICC is prompt difficulty?

Per completion i of prompt g:
  R_gi = reference verdict (flex if flex parses every completion in the group,
         else loose) -- the reference the paper's error indicator uses
  S_gi = strict verdict
  e_gi = 1[S_gi != R_gi] = R_gi * (1 - S_gi)   (strict never accepts what the
         reference rejects; checked below)
Prompt-level:  s_g = P(R=1 | g)            solve rate (difficulty = 1 - s_g)
               f_g = P(S=0 | R=1, g)       format failure among accepted answers
               pi_g = P(e=1 | g) = s_g f_g
With i.i.d. completions the pooled ICC targets rho = Var(pi) / (mu (1 - mu)).

Decomposition of Var(pi) by conditioning on the solve rate:
  Var(pi) = f*^2 Var(s)                          difficulty at the common format rate
          + [Var(E[pi|s]) - f*^2 Var(s)]          format rate that changes with difficulty
          + [Var(pi) - Var(E[pi|s])]              format variation at a given difficulty
with f* = mu / E[s] (pooled format-failure rate, which keeps mu unchanged).
E[pi|s] is approximated by the L2 projection of pi onto polynomials in s of
degree d <= 4 (the highest degree whose Gram matrix is estimable from k = 8).

Every moment used is estimated without bias from a group's counts
(a = accepted, x = errors), because completions are i.i.d. given the prompt:
  E[s^j]        = E[ C(a, j) / C(k, j) ]
  E[pi s^m]     = E[ x C(a-1, m) / (k C(k-1, m)) ]
  E[pi^2]       = E[ x (x-1) / (k (k-1)) ]
so the binomial noise of 8 samples is removed exactly, with no sample split
or shrinkage. This is exact under a fixed reference (--reference loose). Under
the paper's per-group reference, verdicts in a group are exchangeable but not
independent, and the same formulas estimate averages over pairs and tuples of
distinct completions in a group, as the ANOVA ICC does.
Confidence intervals resample whole groups.

Usage:
  python src/decompose_difficulty.py --verdicts outputs/verdicts_full \
      --rollouts data/grpo_groups --out results/difficulty_decomposition.json
  python src/decompose_difficulty.py --selftest [--reps 20]
  python src/decompose_difficulty.py ... --reference loose   (LOOSE as the reference everywhere)
  python src/decompose_difficulty.py --counts results/prompt_counts.csv.gz \
      [--reference loose] --out ...    (same results from the published count table)
"""

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from math import comb

import numpy as np

K = 8
MAX_DEG = 4


# ---------------------------------------------------------------- estimator
def _comb_vec(n, r):
    n = np.asarray(n)
    out = np.array([comb(int(v), r) if v >= r else 0 for v in n.ravel()], dtype=float)
    return out.reshape(n.shape)


def moments(a, x, w, k=K):
    """Unbiased moment estimates from per-cell counts a, x with weights w."""
    a, x, w = map(np.asarray, (a, x, w))
    W = w.sum()
    Es = [float((w * _comb_vec(a, j)).sum() / comb(k, j) / W) for j in range(k + 1)]
    am1 = np.maximum(a - 1, 0)
    Eps = [float((w * x * _comb_vec(am1, m)).sum() / (k * comb(k - 1, m)) / W)
           for m in range(k)]
    Epp = float((w * x * (x - 1)).sum() / (k * (k - 1)) / W)
    return Es, Eps, Epp


def decompose(Es, Eps, Epp):
    mu, sbar = Eps[0], Es[1]
    var_s = Es[2] - sbar ** 2
    var_pi = Epp - mu ** 2
    denom = mu * (1 - mu)
    fstar = mu / sbar
    diff_common = fstar ** 2 * var_s
    proj = {}
    for d in range(1, MAX_DEG + 1):
        G = np.array([[Es[i + j] for j in range(d + 1)] for i in range(d + 1)])
        b = np.array(Eps[: d + 1])
        proj[d] = float(b @ np.linalg.solve(G, b) - mu ** 2)
    var_cond = proj[MAX_DEG]
    return {
        "mu": mu, "mean_solve_rate": sbar, "var_solve_rate": var_s,
        "pooled_format_failure_fstar": fstar,
        "var_pi": var_pi, "rho_total": var_pi / denom,
        "rho_difficulty_common_format": diff_common / denom,
        "rho_format_tracking_difficulty": (var_cond - diff_common) / denom,
        "rho_explained_by_solve_rate": var_cond / denom,
        "rho_format_at_given_difficulty": (var_pi - var_cond) / denom,
        "rho_explained_by_degree": {d: v / denom for d, v in proj.items()},
    }


def cells(groups):
    c = Counter((a, x) for a, x in groups)
    keys = list(c)
    return (np.array([k_[0] for k_ in keys]), np.array([k_[1] for k_ in keys]),
            np.array([c[k_] for k_ in keys], dtype=float))


def analyse(groups, n_boot, seed):
    a, x, w = cells(groups)
    point = decompose(*moments(a, x, w))
    rng = np.random.default_rng(seed)
    N = int(w.sum())
    boots = defaultdict(list)
    for _ in range(n_boot):
        wb = rng.multinomial(N, w / N).astype(float)
        if (wb * x).sum() == 0:
            continue
        r = decompose(*moments(a, x, wb))
        for key, v in r.items():
            if not isinstance(v, dict):
                boots[key].append(v)
    out = {"n_groups": N}
    for key, v in point.items():
        if isinstance(v, dict):
            out[key] = {str(d): round(val, 4) for d, val in v.items()}
        else:
            bs = np.array(boots[key])
            out[key] = {"est": round(v, 5),
                        "ci95": [round(float(np.quantile(bs, 0.025)), 5),
                                 round(float(np.quantile(bs, 0.975)), 5)]}
    for key in ("rho_difficulty_common_format", "rho_format_tracking_difficulty",
                "rho_explained_by_solve_rate", "rho_format_at_given_difficulty"):
        out[key]["share_of_rho"] = round(point[key] / point["rho_total"], 4)
    return out


# ---------------------------------------------------------------- self-test
EF_FRAGILE, EF_ROBUST = 4 / 5.5, 0.2 / 20.2      # means of Beta(4, 1.5), Beta(0.2, 20)


def _scenario(p_fragile, n, seed, const_f=None):
    """Plant (s, f) with P(fragile | s) = p_fragile(s); return truth and estimate.

    The truth for the solve-rate term is the exact Var(E[pi|s]), computed from
    the known E[f|s], not a polynomial fit, so the projection's bias shows.
    """
    rng = np.random.default_rng(seed)
    s = np.where(rng.random(n) < 0.6, rng.beta(0.3, 6, n), rng.beta(3, 1.2, n))
    if const_f is None:
        p = p_fragile(s)
        f = np.where(rng.random(n) < p, rng.beta(4, 1.5, n), rng.beta(0.2, 20, n))
        cond = s * (p * EF_FRAGILE + (1 - p) * EF_ROBUST)          # exact E[pi | s]
    else:
        f = np.full(n, const_f)
        cond = s * const_f
    pi = s * f
    mu = pi.mean(); denom = mu * (1 - mu)
    truth = {"rho_total": pi.var() / denom,
             "rho_difficulty_common_format": (mu / s.mean()) ** 2 * s.var() / denom,
             "rho_explained_by_solve_rate": cond.var() / denom}
    truth["rho_format_at_given_difficulty"] = truth["rho_total"] - truth["rho_explained_by_solve_rate"]
    R = rng.random((n, K)) < s[:, None]
    E = R & (rng.random((n, K)) < f[:, None])
    groups = list(zip(R.sum(1).tolist(), E.sum(1).tolist()))
    return truth, decompose(*moments(*cells(groups))), groups


def selftest(n=400_000, seed=0, reps=1):
    """Plant known (s, f) distributions, compare estimates with the truth."""
    # main scenario: bimodal solve rates, harder prompts -> fragile formats (smooth)
    truth, est, groups = _scenario(lambda s: 0.05 + 0.25 * (1 - s), n, seed)
    from pilot_gate import icc_binary
    icc = icc_binary([[1] * xx + [0] * (K - xx) for _, xx in groups[:100_000]])[0]
    print(f"{'quantity':<34}{'planted':>10}{'estimated':>11}")
    for key in truth:
        print(f"{key:<34}{truth[key]:>10.4f}{est[key]:>11.4f}")
    print(f"{'one-way ANOVA ICC (100k groups)':<34}{'':>10}{icc:>11.4f}")
    # solve-rate term under other shapes of E[pi|s]
    print(f"\n{'scenario':<30}{'rho':>8}{'true expl.':>12}{'est. d=4':>10}   est. by degree d=1..4")
    shapes = [("constant format (f = 0.1)", None, 0.1),
              ("smooth (main scenario)", lambda s: 0.05 + 0.25 * (1 - s), None),
              ("step at s = 0.5", lambda s: np.where(s < 0.5, 0.40, 0.05), None),
              ("step at s = 0.9", lambda s: np.where(s > 0.9, 0.50, 0.03), None),
              ("spike near s = 0", lambda s: np.where(s < 0.05, 0.60, 0.05), None),
              ("band 0.4 < s < 0.6", lambda s: np.where((s > 0.4) & (s < 0.6), 0.80, 0.03), None)]
    for name, shape, cf in shapes:
        t, e, _ = _scenario(shape, n, seed, const_f=cf)
        by_d = " ".join(f"{e['rho_explained_by_degree'][d]:.4f}" for d in range(1, MAX_DEG + 1))
        print(f"{name:<30}{t['rho_total']:>8.4f}{t['rho_explained_by_solve_rate']:>12.4f}"
              f"{e['rho_explained_by_solve_rate']:>10.4f}   {by_d}")
    if reps > 1:
        # Monte Carlo error of (estimate - planted): is the gap noise or bias?
        print(f"\nestimate - planted over {reps} independent simulations (mean +- s.e.)")
        for name, shape, cf in [("smooth (main scenario)", lambda s: 0.05 + 0.25 * (1 - s), None),
                                ("constant format (f = 0.1)", None, 0.1)]:
            d = defaultdict(list)
            for r in range(reps):
                t, e, _ = _scenario(shape, n, seed + 1000 + r, const_f=cf)
                for key in t:
                    d[key].append(e[key] - t[key])
            print(name)
            for key, v in d.items():
                v = np.array(v)
                print(f"  {key:<34}{v.mean():>+10.5f} +- {v.std(ddof=1) / np.sqrt(reps):.5f}"
                      f"   (sd of one run {v.std(ddof=1):.5f})")


# ---------------------------------------------------------------- data
def load(verdict_dir, rollout_dir, reference="paper"):
    rows = defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(verdict_dir, "*_verdicts.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows[r["group_id"]].append((r["cid"], r["verdicts"]))
    source = {}
    for fp in sorted(glob.glob(os.path.join(rollout_dir, "*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                source[g["group_id"]] = g["source"]
                cids = sorted(c["cid"] for c in g["completions"])
                assert cids == list(range(K)), f"rollout group {g['group_id']}: cids {cids}"
    # integrity: same groups on both sides, each with completions 0..K-1 exactly once
    assert set(rows) == set(source), "verdict and rollout group sets differ"
    groups, bad = [], 0
    for gid, cv in rows.items():
        cv.sort(key=lambda t: t[0])
        assert [c for c, _ in cv] == list(range(K)), f"verdict group {gid}: cids {[c for c, _ in cv]}"
        vs = [v for _, v in cv]
        # "paper": flex if flex parses all 8 completions, else loose (chosen per
        # group, so a verdict depends on its siblings); "loose": loose for every
        # group, so each verdict depends only on its own completion
        if reference == "loose":
            ref = "loose"
        else:
            ref = "flex" if all(v["flex"] is not None for v in vs) else "loose"
        R = [v[ref] for v in vs]
        S = [v["strict"] for v in vs]
        bad += sum(1 for r, s_ in zip(R, S) if s_ == 1 and r == 0)
        e = [int(s_ != r) for r, s_ in zip(R, S)]
        groups.append({"source": source[gid], "ref": ref, "a": sum(R), "x": sum(e)})
    return groups, bad


def load_counts(path, reference="paper"):
    """The same groups from the per-prompt count table (export_counts.py)."""
    import csv
    import gzip
    groups = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if reference == "loose":
                groups.append({"source": r["source"], "ref": "loose",
                               "a": int(r["a_loose"]), "x": int(r["x_loose"])})
            else:
                groups.append({"source": r["source"], "ref": r["reference"],
                               "a": int(r["a_paper"]), "x": int(r["x_paper"])})
    return groups, 0      # export_counts.py asserts that strict never accepts more


REFERENCE_TEXT = {
    "paper": "flex if flex parses all 8 completions, else loose (paper's rule)",
    "loose": "loose for every group (fixed reference; each verdict depends only on its own completion)",
}


def format_failure_population(groups, amin):
    """All-or-nothing at the level of the true f_g, not the observed x/a.

    Among groups with a >= amin (a >= 2 is needed), given a the accepted
    answers are i.i.d. with failure probability f_g, so
      x / a                    is unbiased for f_g
      x (a - x) / (a (a - 1))  is unbiased for f_g (1 - f_g).
    ICC_f = 1 - E[f(1-f)] / (fbar (1 - fbar)) is the share of the variance of
    the format-failure indicator that lies between prompts (1 = every f_g is 0
    or 1). Markov: P(delta <= f_g <= 1 - delta) <= E[f(1-f)] / (delta (1 - delta)).
    """
    a = np.array([g["a"] for g in groups if g["a"] >= amin], dtype=float)
    x = np.array([g["x"] for g in groups if g["a"] >= amin], dtype=float)
    fbar = float((x / a).mean())
    q = float((x * (a - x) / (a * (a - 1))).mean())
    return {"groups": int(len(a)), "mean_f": round(fbar, 4), "mean_f_1_minus_f": round(q, 5),
            "icc_format_failure": round(1 - q / (fbar * (1 - fbar)), 3),
            "max_share_with_f_in_[0.1,0.9]": round(q / 0.09, 3),
            "max_share_with_f_in_[0.05,0.95]": round(q / 0.0475, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts")
    ap.add_argument("--rollouts")
    ap.add_argument("--counts", help="per-prompt count table instead of --verdicts/--rollouts")
    ap.add_argument("--out")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reps", type=int, default=1,
                    help="with --selftest: repeat the main scenarios to get Monte Carlo errors")
    ap.add_argument("--reference", choices=["paper", "loose"], default="paper",
                    help="reference verifier in the error definition")
    args = ap.parse_args()
    if args.selftest:
        selftest(reps=args.reps)
        return

    if args.counts:
        groups, bad = load_counts(args.counts, args.reference)
    else:
        groups, bad = load(args.verdicts, args.rollouts, args.reference)
    assert bad == 0, f"{bad} completions accepted by strict but rejected by the reference"
    ax = lambda gs: [(g["a"], g["x"]) for g in gs]
    report = {
        "definitions": {
            "reference": REFERENCE_TEXT[args.reference],
            "solve_rate": "s_g = P(reference accepts | g); difficulty = 1 - s_g",
            "format_failure": "f_g = P(strict rejects | reference accepts, g)",
            "error": "e = 1[strict != reference] = R (1 - S); pi_g = s_g f_g",
        },
        "strict_accepts_reference_rejects": bad,
        "solve_count_distribution": dict(sorted(Counter(g["a"] for g in groups).items())),
        "pooled": analyse(ax(groups), args.n_boot, args.seed),
        "by_source": {},
        "by_reference": {},
    }
    for key, field in (("by_source", "source"), ("by_reference", "ref")):
        for val in sorted({g[field] for g in groups}):
            report[key][val] = analyse(ax([g for g in groups if g[field] == val]),
                                       args.n_boot, args.seed)
    # where do errors sit? groups with errors, by observed solve count
    err_by_a = Counter(); grp_by_a = Counter()
    for g in groups:
        grp_by_a[g["a"]] += 1
        err_by_a[g["a"]] += g["x"]
    report["errors_by_solve_count"] = {
        a_: {"groups": grp_by_a[a_], "errors": err_by_a[a_]} for a_ in sorted(grp_by_a)}
    # format failure among groups with accepted answers: how concentrated?
    fhat = [g["x"] / g["a"] for g in groups if g["a"] > 0]
    report["observed_format_failure_among_solved_groups"] = {
        "groups": len(fhat),
        "f_hat=0": sum(1 for v in fhat if v == 0),
        "0<f_hat<1": sum(1 for v in fhat if 0 < v < 1),
        "f_hat=1": sum(1 for v in fhat if v == 1),
    }
    # all-or-nothing pattern for every threshold on the number of accepted answers
    # (at a = 1 the observed f_hat can only be 0 or 1, so low thresholds flatter it)
    report["format_failure_by_threshold"] = {}
    for t in range(1, K + 1):
        fh = [g["x"] / g["a"] for g in groups if g["a"] >= t]
        report["format_failure_by_threshold"][f"a>={t}"] = {
            "groups": len(fh),
            "f_hat=0": round(sum(v == 0 for v in fh) / len(fh), 4),
            "f_hat=1": round(sum(v == 1 for v in fh) / len(fh), 4),
            "mixed": round(sum(0 < v < 1 for v in fh) / len(fh), 4)}
    # the same question for the true f_g, which x / a only estimates noisily
    report["format_failure_population"] = {
        f"a>={t}": format_failure_population(groups, t) for t in (2, 4)}
    # groups whose reward signal STRICT erases: reference accepts some but not all
    # answers (a usable group), yet STRICT rejects every one (degenerate, all 0)
    lost = sum(1 for g in groups if 0 < g["a"] < K and g["x"] == g["a"])
    allacc = sum(1 for g in groups if g["a"] == K and g["x"] == K)
    report["strict_rejects_every_accepted_answer"] = {
        "mixed_reference_groups_made_all_zero": lost,
        "all_accepted_groups_made_all_zero": allacc,
        "share_of_groups": round((lost + allacc) / len(groups), 4)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
