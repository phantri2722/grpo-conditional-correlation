# Verifier-error correlation for the original triangle prompt

The estimated correlation between verifier errors on two completions in the same request was **0.0043** for both the strict and loose verifiers. The 95% group-bootstrap interval was **[−0.0249, 0.0321]**. For this prompt and sampling setup, the result is consistent with zero or small pairwise error correlation, even though both verifiers misgraded **13.5%** of responses.

## Experimental setup

> Find the area of the triangle with vertices (3,-5), (-2,0), and (1,-6).

The correct area is $15/2=7.5$ square units. The run used Qwen2.5-1.5B-Instruct with temperature 0.9, top-p 0.95, and a 640-token completion limit. The system instruction was `You are a careful mathematical reasoner. Think step by step, then give the final answer inside \boxed{}.` The dataset contains 100 requests of eight completions each. Request seeds advance by eight, giving 800 distinct completion seeds. [Disjoint-seed rollout data](../outputs/100_groups_disjoint.jsonl)

## Grading and estimation

The extractor took the last boxed answer when present and used a fallback for unboxed responses. Mathematical correctness was assessed against the exact value $15/2$, using exact equivalence for boxed values and review in context for fallback responses. A response that clearly stated the correct area counted as correct even if it was later truncated.

Each verifier graded the extracted raw answer with **7.5** as the reference string. A completion's error indicator was 1 if the verifier verdict differed from its mathematical correctness label and 0 if they agreed. For each verifier, the one-way binary intraclass correlation coefficient (ICC) used eight-completion requests as groups, holding the prompt fixed. The 95% interval used 10,000 bootstrap resamples of whole requests. A verifier abstention made its entire group ineligible for that verifier's ICC. [Extractor](../src/extract.py) · [Verifier configurations](../src/rule_verify.py) · [ICC analysis](../src/verifier_icc.py)

## Results

| Verifier | Fully gradable groups | Errors in those groups | Conditional ICC | 95% interval |
|---|---:|---:|---:|---|
| Strict | 100 | 108 of 800 | 0.0043 | [−0.0249, 0.0321] |
| Loose | 100 | 108 of 800 | 0.0043 | [−0.0249, 0.0321] |
| Numeric | 83 | 0 of 664 | Undefined | — |
| Flex | 83 | 0 of 664 | Undefined | — |

The model gave the correct area in **694 of 800 completions (86.75%)**. Strict and loose accepted 586 correct answers and correctly rejected all 106 incorrect responses. Their 108 errors were all false rejections. Across 100 requests, 34 had zero errors, 34 had one, 22 had two, and 10 had three.

| Form of mathematically correct answer | Count | Strict verdict |
|---|---:|---|
| Boxed decimal `7.5`, classified as `small_numeric` | 586 | Accept |
| Boxed LaTeX fraction `\frac{15}{2}`, classified as `latex_frac` | 97 | Reject |
| Correct answer recovered through an extraction fallback | 11 | Reject |

Numeric and flex each returned no verdict for 18 responses across 17 requests. All 782 verdicts each issued agreed with the correctness labels. Their error indicators had zero variance among fully gradable groups, so their ICCs were undefined.

Four completions hit the token limit, each in a different request. Excluding those four requests gave a strict ICC of **0.0038** with a 95% interval of **[−0.0261, 0.0324]**.

## Interpretation

For this triangle prompt, the results suggest little pairwise clustering of strict and loose verifier errors. The estimate describes two completions from the same request under this specific model and decoding setup. It leaves higher-order dependence among all eight completions and behavior on other prompts open. Xin’s pooled ICC also includes variation in verifier error rates across prompts, so it addresses a different sampling question. [Xin, §3.4](https://arxiv.org/html/2609.06386v1#S3.SS4)
