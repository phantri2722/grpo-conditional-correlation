# Verifier-error correlation across three triangle prompts

Pooling 300 requests across three prompts gave a **strict and loose verifier-error ICC of 0.0702** (95% bootstrap interval **[0.0443, 0.0959]**). The three fixed-prompt estimates were close to zero. Each prompt contributed 100 requests of eight completions from Qwen2.5-1.5B-Instruct at temperature 0.9 and top-p 0.95.

**Token-budget difference.** The original triangle used a **640-token** completion cap. The larger-coordinate and positive-$a$ prompts used **2,048 tokens**. The original triangle rerun at 2,048 tokens is in progress, so this report records the mixed-budget estimates.

## Fixed-prompt and pooled estimates

| Prompt | Token cap | Model failures | Strict and loose errors | ICC | 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Original triangle, area $7.5$ | 640 | 106/800 (13.25%) | 108/800 (13.50%) | 0.0043 | [−0.0249, 0.0321] |
| Larger-coordinate triangle, area $7.5$ | 2,048 | 604/800 (75.50%) | 18/800 (2.25%) | 0.0108 | [−0.0206, 0.0468] |
| Positive-$a$ triangle, solution $4.5$ | 2,048 | 747/800 (93.38%) | 3/800 (0.38%) | −0.0025 | [−0.0076, 0.0000] |
| **Pooled** | **Mixed** | **1,457/2,400 (60.71%)** | **129/2,400 (5.38%)** | **0.0702** | **[0.0443, 0.0959]** |

A verifier error is a disagreement between the verdict and the completion’s mathematical correctness label. All 129 strict and loose errors were false rejections. Numeric and flex each made zero errors in all 176 groups where they graded every completion, so their pooled ICCs were undefined. The eligible group counts were 83, 93, and 0 for the three prompts respectively. [Verifier configurations](../src/rule_verify.py) · [ICC analysis](../src/verifier_icc.py)

The one-way ICC treats each request as a group. Intervals used 10,000 bootstrap resamples of whole requests. The pooled bootstrap fixed the number of requests per prompt and resampled the shared-seed requests from the two harder prompts together. The positive-$a$ interval uses the 95.1% of resamples with a defined ICC. Its three observed errors occurred in three separate requests, which limits what this estimate says about clustering.

## Contribution of differences across prompts

A direct decomposition of the pooled **pairwise correlation** gave **0.0696**, close to the one-way ICC. Differences in prompt-level verifier error rates contributed **0.0661**, about **95%** of that correlation, and average within-prompt covariance contributed **0.0035** on the same scale. This illustrates Xin’s mechanism: a pair of completions shares its prompt’s error rate, which can create positive marginal correlation when prompts are pooled. [Xin, §3.4](https://arxiv.org/html/2609.06386v1#S3.SS4)

Here, verifier errors became less frequent as the model’s failure rate rose. The harder prompts produced fewer correct answers that could be falsely rejected, and the observed rejection rate among correct answers also fell from 15.6% to 9.2% to 5.7%. The decomposition measures the contribution of heterogeneous error rates in these runs. The mixed token budgets and three-prompt sample limit conclusions about difficulty itself.

## Data inputs

The source rollouts under `outputs/` were `100_groups_disjoint.jsonl`, `100_groups_large_coordinate_2048_disjoint.jsonl`, and `100_groups_positive_a_2048_disjoint.jsonl`. The merged analysis file is `outputs/three_prompts_combined_graded.jsonl`. [Original triangle report](original-triangle-report.md)
