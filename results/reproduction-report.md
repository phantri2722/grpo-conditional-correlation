# Reproduction of Xin (2026) on our Qwen2.5-1.5B corpus

On our own 49,864 groups, the paper's pooled within-group error correlation reproduces: **ρ = 0.514 [0.495, 0.533]**, against the paper's **0.530 [0.500, 0.560]**. The two intervals overlap, and the Kish effective sample size is 1.74 of 8, against the paper's 1.70. Mean rewards and group degeneracy match the paper's Table 3 to within about 0.01 once inapplicable NUMERIC/FLEX verdicts fall back to LOOSE. Eight of the nine answer-form categories in Table 2 also agree. This establishes that our corpus and pipeline reproduce the paper's headline number, so the difficulty decomposition that follows applies directly to it. [Xin (2026)](https://arxiv.org/abs/2609.06386)

## Corpus and method

| | Paper | This reproduction |
|---|---:|---:|
| Policy | Qwen2.5-1.5B-Instruct | Qwen2.5-1.5B-Instruct |
| Sampling | k = 8, temperature 0.9, top-p 0.95 | k = 8, temperature 0.9, top-p 0.95, seed 20260904 |
| Prompt pool | 50k (GSM8K, MATH, DeepMath) | The author's released pool: 49,864 prompts |
| Complete groups | 24,998 | **49,864** (34,895 DeepMath, 7,496 MATH, 7,473 GSM8K) |
| Completions | 199,984 | 398,912 |

Our corpus is about twice the paper's because we sampled every prompt in the released pool, and no group was dropped. The paper does not say which 24,998 prompts it used. Its per-category group counts are close to half of ours in every category, which fits a roughly random half.

Answer extraction and categories come from the generation pipeline. The four rule verifiers (STRICT, LOOSE, NUMERIC, FLEX) are the author's code, unchanged. The error indicator, the modal-category rule, the one-way ICC estimator and the group-level bootstrap (400 resamples, seed 7) are taken unchanged from the author's `pilot_gate.py`. [Verifier pass](../src/rule_verify.py) · [Author's gate and ICC code](../src/pilot_gate.py) · [Reproduction script](../src/reproduce_paper.py) · [Full numeric output](reproduction.json)

## What the error indicator measures

The paper defines e_i only as "an error on completion i". The author's code defines it this way (`pilot_gate.py`, lines 358–365):

- If FLEX can parse **every** completion in the group: e_i = 1[STRICT ≠ FLEX].
- Otherwise, for the **whole** group: e_i = 1[STRICT ≠ LOOSE].

So e_i is a disagreement between verifiers, with no human correctness labels involved. The code calls it a "preliminary rho proxy" with FLEX as a "reference truth". On our corpus:

| Property | Value |
|---|---:|
| Groups using the FLEX reference | 10,081 (20.2%) |
| Groups using the LOOSE fallback | **39,783 (79.8%)** |
| Completions with e_i = 1 | 5,726 / 398,912 (**1.44%**) |
| Disagreements where STRICT rejects and the reference accepts | **5,726 (100%)** |
| Disagreements where STRICT accepts and the reference rejects | 0 |

Three consequences follow for interpreting the paper's ρ:

1. **It mostly measures STRICT against LOOSE.** The code comment describes the fallback as covering "rare symbolic answers", but it applies to 80% of groups. One unparseable completion, such as `\text{Yes}`, or a non-numeric gold answer is enough to trigger it.
2. **Every error is a STRICT false rejection relative to a more lenient reference.** e_i = 1 exactly when the reference accepts an answer and STRICT rejects it. This gives π_g = s_g · f_g, where s_g is the reference-acceptance rate (difficulty) and f_g is STRICT's rejection rate among accepted answers (format). That is the structure the decomposition will use.
3. **Errors are rare: 1.44% of completions.** The ICC is high because those few errors are concentrated in a small number of prompts.

| Reference | Groups | Error rate | ICC [95% interval] |
|---|---:|---:|---:|
| FLEX | 10,081 | 2.16% | 0.660 [0.626, 0.692] |
| LOOSE fallback | 39,783 | 1.25% | 0.450 [0.425, 0.472] |
| **Pooled** | **49,864** | **1.44%** | **0.514 [0.495, 0.533]** |

## Table 1: pooled correlation

| | Groups | ρ | 95% interval | n_eff of k = 8 |
|---|---:|---:|---:|---:|
| Paper | 24,998 | 0.530 | [0.500, 0.560] | 1.70 |
| **Reproduction** | **49,864** | **0.514** | **[0.495, 0.533]** | **1.74** |

By source:

| Source | Groups | Error rate | ρ [95% interval] |
|---|---:|---:|---:|
| DeepMath | 34,895 | 1.08% | 0.409 [0.379, 0.435] |
| GSM8K | 7,473 | 1.31% | 0.431 [0.383, 0.481] |
| MATH | 7,496 | 3.22% | 0.711 [0.678, 0.738] |

The pooled ρ (0.514) is above the DeepMath and GSM8K values and below MATH. Its value depends on the dataset mix, which is itself a source of between-prompt heterogeneity: MATH prompts have three times the error rate of the others.

## Table 2: correlation by answer category

Each group is assigned its most common completion category, as in the author's code. Categories with fewer than 100 groups are omitted, following the paper.

| Category | Groups (paper) | ρ (paper) | Groups (ours) | Error rate (ours) | ρ (ours) [95% interval] |
|---|---:|---:|---:|---:|---:|
| degree_percent | 109 | −0.001 | 181 | 0.55% | 0.463 [0.283, 0.571] |
| latex_text_unit | 2,444 | −0.001 | 4,736 | 0.06% | 0.035 [−0.000, 0.071] |
| trailing_whitespace | 1,723 | 0.093 | 3,504 | 0.26% | 0.071 [0.030, 0.106] |
| small_numeric | 8,648 | 0.381 | 17,145 | 0.67% | 0.420 [0.373, 0.467] |
| large_numeric | 243 | 0.660 | 462 | 1.92% | 0.478 [0.150, 0.660] |
| latex_frac | 3,826 | 0.469 | 7,692 | 4.01% | 0.452 [0.423, 0.484] |
| interval_or_tuple | 147 | 0.664 | 286 | 33.92% | 0.669 [0.617, 0.722] |
| latex_sqrt | 270 | 0.685 | 539 | 3.83% | 0.625 [0.506, 0.721] |
| symbolic_other | 7,550 | 0.586 | 15,263 | 0.99% | 0.544 [0.500, 0.583] |

The paper's split reproduces. Unit and whitespace categories show correlation near zero, and the fraction, radical, interval and symbolic categories show 0.45–0.67. The one disagreement is **degree_percent**: 0.463 here against −0.001 in the paper. That category has only 8 errors in 1,448 completions, so its ICC depends on where a handful of errors fall, and the wide interval reflects that. The paper's near-zero value is probably the same instability in the other direction; the paper's own §4.3 describes this for large_numeric.

The categories with near-zero correlation are also the ones with the lowest error rates (0.06% and 0.26%). This fits the point in our analysis that ρ_c is a ratio to μ_c(1 − μ_c), so it is unstable when errors are almost absent. [Argument](../docs/Mathematic.md)

## Table 3: group degeneracy

A group is degenerate when all eight rewards are equal. The homogeneous reference is p^k + (1 − p)^k, using the verifier's global mean reward p.

| Verifier | Mean reward (paper) | Mean reward (ours) | Degenerate (paper) | Degenerate (ours) | Reference (ours) | Gap (ours) | Ratio (ours) |
|---|---:|---:|---:|---:|---:|---:|---:|
| STRICT | 0.247 | 0.249 | 0.670 | 0.681 | 0.102 | +0.579 | 6.7× |
| LOOSE | 0.260 | 0.261 | 0.648 | 0.657 | 0.089 | +0.569 | 7.4× |
| NUMERIC | 0.262 | 0.263 | 0.648 | 0.658 | 0.087 | +0.571 | 7.6× |
| FLEX | 0.263 | 0.264 | 0.648 | 0.658 | 0.087 | +0.571 | 7.6× |

NUMERIC and FLEX cannot parse about 66% of answers. The paper's mean rewards are reproduced only when those verdicts fall back to the LOOSE verdict. If an unparseable answer is instead counted as rejected, the mean rewards drop to 0.229 (NUMERIC) and 0.232 (FLEX), and degeneracy rises to 0.745 and 0.741. The paper does not state the fallback. Both versions are in the [full output](reproduction.json).

The paper describes the gap as "roughly 6.3–6.5×". Its own Table 3 gives 0.670/0.104 = 6.4× for STRICT, but 0.648/0.090 = 7.2× for LOOSE and 0.648/0.088 = 7.4× for NUMERIC and FLEX. Our ratios of 6.7–7.6× agree with the table, not the text.

## Remaining differences

- **Corpus size and subset.** We used 49,864 groups and the paper used 24,998, and the paper's subset is not identified. The paper reports that ρ was stable as its corpus grew (0.523 at 2,000 and 4,000 groups, 0.530 at 24,998), so the 0.016 difference is within the expected variation from the subset.
- **Sampling randomness.** The completions are fresh samples, not the paper's. Exact equality is not expected.
- **Category rule.** The paper's text describes a "highest-precedence primary category". The author's code uses each group's most common completion category, and we followed the code.

## Reproducing these numbers

```bash
python src/rule_verify.py --rollouts data/grpo_groups --out_dir outputs/verdicts_full
python src/reproduce_paper.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/reproduction.json
```

The verifier pass takes about 2 minutes on CPU and writes 104 MB of per-completion verdicts. The analysis takes about 20 seconds.
