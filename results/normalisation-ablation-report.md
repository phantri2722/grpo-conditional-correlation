# Which string rules cause the verifier-error correlation?

Two string rules account for most of the format effect. Removing spaces accounts for **49.5%** of the between-prompt error variance behind the paper's correlation, and rewriting `\dfrac` as `\frac` accounts for **34.5%**. Together the six LOOSE rules remove **85.7%** of that variance and **88%** of the errors. The `\dfrac` effect sits entirely in the gold answers: 8.7% of gold strings use `\dfrac`, but only 0.05% of accepted completions do, so normalising the gold side alone removes it. Spaces must be removed on both sides, because removing them from one side creates as many mismatches as it fixes.

The pooled ICC gives the opposite impression. After all six rules, ρ *rises* from 0.514 to 0.589, because the 12% of errors that remain are even more concentrated in a few prompts. ρ measures how concentrated errors are across prompts, not how many there are, so neither ρ nor its Kish effective sample size indicates how large the problem is. This ablation follows the [difficulty decomposition](difficulty-decomposition-report.md), which found that solve rate explains only 3.4% of ρ and left 96.6% as a residual between prompts. [Ablation script](../src/normalisation_ablation.py) · [Full numeric output](normalisation_ablation.json)

## Design

The paper's error is e = 1[STRICT ≠ reference], where the reference is FLEX if FLEX parses all eight completions in a group and LOOSE otherwise. LOOSE is STRICT plus six string rules, applied in this order:

| Rule | Operation |
|---|---|
| `trailing_period` | Strip trailing `.` |
| `spaces` | Remove spaces |
| `commas` | Remove commas |
| `left_right` | Remove `\left` and `\right` |
| `dollar` | Remove `$` |
| `dfrac` | Rewrite `\dfrac` and `\tfrac` as `\frac` |

We add subsets of these rules to STRICT, keep the reference and the completions fixed, and recompute the errors. With all six rules on both sides, the modified STRICT matches LOOSE on all 398,912 completions; the script checks this. Any errors left after that are equivalences only FLEX recognises, in groups that use FLEX as the reference. No rule made STRICT accept an answer the reference rejects.

This is an intervention on the verifier, not an observational comparison, so each rule's effect is an exact counterfactual for this corpus: an accounting over fixed completions, not a statistical estimate of a causal effect. All 64 rule subsets were evaluated on both sides. Each rule's Shapley value averages its marginal effect over every order of adding rules, so the values add up exactly to the total change. Intervals come from 1,000 resamples of whole groups.

**Choice of scale.** ρ = Var(π)/(μ(1 − μ)) is a ratio, and normalisation changes both the numerator and the denominator. The attribution therefore uses the numerator, Var(π). This is the between-prompt variance of the error rate, and it equals the covariance between two completions' errors in the same group. Baseline Var(π) is 0.00727.

## Effect of each rule

Rules are applied to both the gold answer and the completion.

| Rule | Share of Var(π) removed [95% interval] | Share of errors removed | Change in ρ |
|---|---:|---:|---:|
| `spaces` | **49.5%** [45.6, 53.5] | 38.3% | −0.090 |
| `dfrac` | **34.5%** [30.7, 38.2] | 43.6% | +0.095 |
| `commas` | 0.9% [0.2, 1.9] | 1.1% | +0.005 |
| `trailing_period` | 0.6% [0.1, 1.3] | 4.0% | +0.056 |
| `left_right` | 0.4% [0.1, 0.7] | 0.5% | +0.004 |
| `dollar` | 0.0% | 0.2% | +0.005 |
| **All six** | **85.7%** | **87.7%** | **+0.075** |

Change in ρ is the Shapley change in ρ; a positive value means the rule increases ρ.

`trailing_period` removes 4% of errors but only 0.6% of the variance. Its errors are spread across many prompts, so they add little to the clustering. The reverse holds for `spaces`: its errors are concentrated in a few prompts, so it removes a larger share of the variance than of the errors.

## Gold side or completion side?

Each rule applied to one side only, with the remaining Var(π) as a share of the baseline (lower is better):

| Rule | Gold only | Completion only | Both sides |
|---|---:|---:|---:|
| `dfrac` | **66.7%** | 100.9% | 66.1% |
| `spaces` | 140.3% | 113.0% | **51.4%** |
| `commas` | 111.9% | 112.7% | 99.1% |
| All six | 108.7% | 135.0% | **14.3%** |

How often each rule changes a string:

| Rule | Gold answers changed | Accepted completions changed |
|---|---:|---:|
| `dfrac` | 8.7% | 0.05% |
| `spaces` | 9.6% | 4.7% |
| `commas` | 2.9% | 1.7% |
| `left_right` | 0.3% | 0.2% |
| `trailing_period` | 0.01% | 0.2% |
| `dollar` | 0.1% | 0.02% |

- **`\dfrac` is a gold-side problem.** The policy almost never writes `\dfrac`, but 8.7% of gold answers use it. Normalising the gold answer alone removes the full effect (66.7% remaining against 66.1% with both sides), and normalising completions alone does nothing.
- **Spaces are a mismatch problem.** Both gold answers and completions contain spaces, but inconsistently. Removing spaces from one side only *raises* Var(π) by 13–40%, because it breaks matches that were exact before. The fix only works when applied to both sides.
- **One-sided normalisation of everything makes things worse.** Applying all six rules to the gold side only raises Var(π) by 9%, and to completions only by 35%. Normalisation must be applied to both sides.

## What remains after all six rules

After all six rules, errors remain in 206 groups (0.18% of completions), all in groups that use FLEX as the reference. They are numeric equivalences that no string rule can fix:

| Gold answer | Accepted completion | Count |
|---|---|---:|
| `4` | `4.00` | 42 |
| `3` | `3.00` | 38 |
| `1` | `1.00` | 30 |
| `2/15` | `\frac{2}{15}` | 16 |
| `6.125` | `\frac{49}{8}` | 8 |
| `.175` | `0.175` | 8 |
| `27201` | `27200` | 8 |

Most are trailing decimal zeros, which this policy produces for whole prompts at a time. That is why the remaining errors are highly concentrated and ρ rises. The `27201`/`27200` pair is a false acceptance by FLEX, whose 10⁻⁴ relative tolerance lets 27200 match 27201; it is not a STRICT error.

## Implications

1. **The paper's correlation is mostly two string conventions.** Spaces and `\dfrac` account for 84% of the between-prompt error variance. The rest is mostly trailing decimal zeros. All three can be fixed with simple normalisation applied to both sides before comparison, which LOOSE already does for the first two.
2. **ρ is the wrong measure of severity.** Removing 88% of the errors with all six rules raised ρ from 0.514 to 0.589, while removing 82% with spaces and `\dfrac` alone lowered it to 0.454. A deterministic bias for each prompt produces a high ICC at any error rate, so the Kish effective sample size computed from ρ says nothing about how much a verifier harms training. The error rate, Var(π), or the number of affected groups are better summaries.
3. **This supplies the mechanism the decomposition could not.** The residual found earlier is concrete. It is mainly gold answers written with `\dfrac` and spaces, and the attribution is exact because only the verifier changes while the completions are held fixed.

## Caveats

- **The reference is fixed, so the ablation only explains the paper's proxy error.** Rules that the reference itself does not apply are not tested.
- **Rule order.** Each rule is a substring operation applied in LOOSE's fixed order. The Shapley values average over the order in which rules are *added*, but the order in which they are *applied* to a string stays fixed. For these six rules, application order only matters in edge cases such as `7.5. ` (space after the trailing period).
- **One policy.** The prevalence of `\dfrac` and spaces in completions reflects Qwen2.5-1.5B's habits. The gold-side shares reflect the released prompt pool (49,864 prompts).

## Reproducing these numbers

```bash
python src/normalisation_ablation.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/normalisation_ablation.json
```

This takes about a minute. It needs the verdicts from `src/rule_verify.py` and the rollouts in `data/grpo_groups`. Without the rollouts, `python src/normalisation_ablation.py --counts results/prompt_counts.csv.gz --out <file>` gives the same ρ, error-rate and Shapley results from the published count table, without the three text-based sections (rule prevalence, residual pairs, new false acceptances).
