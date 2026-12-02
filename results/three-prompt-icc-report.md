# Verifier-error correlation across three triangle prompts

Pooling 300 requests across the three prompts gave a **strict verifier-error ICC of 0.0621** and a **loose ICC of 0.0634**. The three fixed-prompt estimates were near zero for both verifiers. Each prompt contributed 100 requests of eight completions from Qwen2.5-1.5B-Instruct at temperature 0.9 and top-p 0.95. All three runs used a **2,048-token completion cap**, and none of the 2,400 responses hit it. The original triangle’s earlier 640-token run is documented separately. [Earlier original triangle report](original-triangle-report.md)

## Fixed-prompt and pooled estimates

| Prompt | Model failures | Strict errors | Strict ICC [95% interval] | Loose errors | Loose ICC [95% interval] |
|---|---:|---:|---:|---:|---:|
| Original triangle, area $7.5$ | 107/800 (13.38%) | 98/800 (12.25%) | 0.0045 [−0.0305, 0.0403] | 97/800 (12.13%) | 0.0075 [−0.0282, 0.0433] |
| Larger-coordinate triangle, area $7.5$ | 604/800 (75.50%) | 18/800 (2.25%) | 0.0108 [−0.0206, 0.0468] | 18/800 (2.25%) | 0.0108 [−0.0206, 0.0468] |
| Positive-$a$ triangle, solution $4.5$ | 747/800 (93.38%) | 3/800 (0.38%) | −0.0025 [−0.0076, 0.0000] | 3/800 (0.38%) | −0.0025 [−0.0076, 0.0000] |
| **Pooled** | **1,458/2,400 (60.75%)** | **119/2,400 (4.96%)** | **0.0621 [0.0292, 0.0959]** | **118/2,400 (4.92%)** | **0.0634 [0.0304, 0.0976]** |

A verifier error is a disagreement between the verdict and the completion’s mathematical correctness label. All strict and loose errors were false rejections. Numeric and flex each made zero errors in their 176 fully gradable groups, so their pooled ICCs were undefined. Their fixed-prompt ICCs were also undefined, with 83 fully gradable groups for the original triangle, 93 for the larger-coordinate triangle, and zero for positive $a$. [Verifier configurations](../src/rule_verify.py) · [ICC analysis](../src/verifier_icc.py)

The one-way ICC treats each request as a group. Intervals used 10,000 bootstrap resamples of whole requests. All three runs used the same request seeds, so the pooled bootstrap resampled the three requests sharing each seed together. The positive-$a$ interval uses the 95.1% of resamples with a defined ICC. Its three observed errors occurred in separate requests, so the interval is driven by resampling those three single-error groups.

## Contribution of differences across prompts

The between-prompt component accounts for most of the pooled pairwise correlation. Two completions from the same request share a prompt and therefore its error rate. Variation in those rates can produce positive pooled correlation even when the within-prompt component is small. The pairwise calculation uses empirical moments and is close to the one-way ICC above. [Xin, §3.4](https://arxiv.org/html/2609.06386v1#S3.SS4)

| Verifier | Pooled pairwise correlation | Between-prompt component | Within-prompt component |
|---|---:|---:|---:|
| Strict | 0.0615 | 0.0577 | 0.0039 |
| Loose | 0.0629 | 0.0568 | 0.0061 |

## Contributions of solve rates and answer formats

Both verifiers accepted every correct boxed decimal and rejected every correct boxed fraction. Strict rejected all correct unboxed responses. Loose accepted one whose extracted answer was `7.5.` because it removes trailing periods. Both correctly rejected every mathematically incorrect response.

| Prompt | Correct boxed decimals | Correct boxed fractions | Correct unboxed responses | Strict false rejection rate | Loose false rejection rate |
|---|---:|---:|---:|---:|---:|
| Original triangle | 595 | 84 | 14 | 98/693 (14.14%) | 97/693 (14.00%) |
| Larger-coordinate triangle | 178 | 17 | 1 | 18/196 (9.18%) | 18/196 (9.18%) |
| Positive $a$ | 50 | 3 | 0 | 3/53 (5.66%) | 3/53 (5.66%) |

For prompt $j$, its overall verifier error rate is $p_j=s_jf_j$, where $s_j$ is the model solve rate and $f_j$ is the false-rejection rate among correct answers. Model failure rate $1-s_j$ is the operational measure of difficulty. To estimate the contribution of solve-rate differences, keep each observed solve rate and give every prompt the same answer-format mix among correct responses. This sets $f_j$ to the pooled false-rejection rate, **119/942 (12.63%)** for strict and **118/942 (12.53%)** for loose.

| Verifier | Observed between-prompt component | Solve-rate contribution at the common format mix | Additional contribution associated with the observed format mixes |
|---|---:|---:|---:|
| Strict | 0.0577 | 0.0398 (69.0%) | 0.0178 (31.0%) |
| Loose | 0.0568 | 0.0395 (69.4%) | 0.0174 (30.6%) |

Both calculations divide the between-prompt variance of the error rates by the observed pooled error variance. Harder prompts in this sample produced fewer correct answers that could be falsely rejected. They also produced a larger share of accepted formats among correct answers. The format contribution is the change from restoring each prompt’s observed mix at its observed solve rate. It includes the interaction between those factors and depends on the common mix used as the reference. These are descriptive contributions for three prompts under a common token budget.

## Data inputs

The new original-triangle run was graded by exact equivalence of boxed answers to $15/2$ and review of unboxed answers in context. The earlier merged analysis file supplied correctness labels for the two harder prompts after their completion text was matched to the raw rollouts. It also contains the historical 640-token original-triangle run. [Original triangle, 2,048 tokens](../outputs/100_groups_original_triangle_2048_disjoint.jsonl) · [Larger-coordinate triangle](../outputs/100_groups_large_coordinate_2048_disjoint.jsonl) · [Positive-$a$ triangle](../outputs/100_groups_positive_a_2048_disjoint.jsonl) · [Earlier merged analysis data](../outputs/three_prompts_combined_graded.jsonl)
