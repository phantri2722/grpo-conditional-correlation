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
or shrinkage. Confidence intervals resample whole groups.

Usage:
  python src/decompose_difficulty.py --verdicts outputs/verdicts_full \
      --rollouts data/grpo_groups --out results/difficulty_decomposition.json
  python src/decompose_difficulty.py --selftest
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
def selftest(n=400_000, seed=0):
    """Plant a known (s, f) distribution, compare estimates with the truth."""
    rng = np.random.default_rng(seed)
    # bimodal solve rates like the real corpus, format failure that depends on s
    s = np.where(rng.random(n) < 0.6, rng.beta(0.3, 6, n), rng.beta(3, 1.2, n))
    p_fragile = 0.05 + 0.25 * (1 - s)              # harder prompts -> fragile formats
    fragile = rng.random(n) < p_fragile
    f = np.where(fragile, rng.beta(4, 1.5, n), rng.beta(0.2, 20, n))
    pi = s * f
    # truth, from the planted values
    mu = pi.mean(); denom = mu * (1 - mu)
    X = np.vstack([s ** j for j in range(MAX_DEG + 1)]).T
    fitted = X @ np.linalg.lstsq(X, pi, rcond=None)[0]
    truth = {"rho_total": pi.var() / denom,
             "rho_difficulty_common_format": (mu / s.mean()) ** 2 * s.var() / denom,
             "rho_explained_by_solve_rate": fitted.var() / denom}
    truth["rho_format_at_given_difficulty"] = truth["rho_total"] - truth["rho_explained_by_solve_rate"]
    # simulate k = 8 completions
    R = rng.random((n, K)) < s[:, None]
    E = R & (rng.random((n, K)) < f[:, None])
    groups = list(zip(R.sum(1).tolist(), E.sum(1).tolist()))
    est = decompose(*moments(*cells(groups)))
    # the one-way ANOVA ICC on the simulated indicators, for comparison
    from pilot_gate import icc_binary
    icc = icc_binary([[1] * xx + [0] * (K - xx) for _, xx in groups[:100_000]])[0]
    print(f"{'quantity':<34}{'planted':>10}{'estimated':>11}")
    for key in truth:
        print(f"{key:<34}{truth[key]:>10.4f}{est[key]:>11.4f}")
    print(f"{'one-way ANOVA ICC (100k groups)':<34}{'':>10}{icc:>11.4f}")


# ---------------------------------------------------------------- data
def load(verdict_dir, rollout_dir):
    rows = defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(verdict_dir, "*_verdicts.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows[r["group_id"]].append(r["verdicts"])
    source = {}
    for fp in sorted(glob.glob(os.path.join(rollout_dir, "*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                source[g["group_id"]] = g["source"]
    groups, bad = [], 0
    for gid, vs in rows.items():
        ref = "flex" if all(v["flex"] is not None for v in vs) else "loose"
        R = [v[ref] for v in vs]
        S = [v["strict"] for v in vs]
        bad += sum(1 for r, s_ in zip(R, S) if s_ == 1 and r == 0)
        e = [int(s_ != r) for r, s_ in zip(R, S)]
        groups.append({"source": source[gid], "ref": ref, "a": sum(R), "x": sum(e)})
    return groups, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts")
    ap.add_argument("--rollouts")
    ap.add_argument("--out")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    groups, bad = load(args.verdicts, args.rollouts)
    assert bad == 0, f"{bad} completions accepted by strict but rejected by the reference"
    ax = lambda gs: [(g["a"], g["x"]) for g in gs]
    report = {
        "definitions": {
            "reference": "flex if flex parses all 8 completions, else loose (paper's rule)",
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
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
