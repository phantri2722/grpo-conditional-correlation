# How much of the verifier-error correlation is prompt difficulty?

Very little. Of the pooled within-group error correlation **ρ = 0.514**, differences in solve rate across prompts explain **0.017 (3.4%)**. The remaining **0.497 (96.6%)** is the residual after that projection: format-failure differences between prompts with the same solve rate, plus any part of the solve-rate relationship the degree-4 polynomial misses. The residual alone does not name a mechanism. Two further results do: the true per-prompt format-failure probability is nearly all-or-nothing (below), and the [normalisation ablation](normalisation-ablation-report.md) traces it to string conventions. The paper's correlation is therefore mostly a prompt-level format effect, not a difficulty effect. For a given prompt, strict either rejects essentially every correct answer or none of them, and which it does is set mainly by how the gold answer is written. A typical case is a gold answer of `\dfrac{1}{6}` against a model that always writes `\frac{1}{6}`. The decomposition uses the paper's own error definition on our 49,864 reproduction groups. [Reproduction](reproduction-report.md) · [Decomposition script](../src/decompose_difficulty.py) · [Full numeric output](difficulty_decomposition.json)

## Definitions

The paper's error compares STRICT with a more lenient reference verifier. The reference is FLEX when FLEX can parse all eight completions in the group, and LOOSE otherwise. STRICT never accepted an answer the reference rejected (0 of 398,912 completions), so each completion's error is

$$e_{gi}=R_{gi}\,(1-S_{gi}),$$

where R is the reference verdict and S is STRICT's verdict. Two prompt-level quantities follow:

| Quantity | Definition | Meaning |
|---|---|---|
| Solve rate s_g | P(reference accepts \| prompt g) | Difficulty is 1 − s_g, as measured on this policy's own attempts |
| Format failure f_g | P(STRICT rejects \| reference accepts, prompt g) | How often a correct answer is lost to its surface form |

The prompt's error rate is then exactly **π_g = s_g · f_g**.

Difficulty here is the model's, not a human's. It describes Qwen2.5-1.5B sampled at temperature 0.9, and "accepted" means accepted by the reference verifier, not checked against human labels. A prompt that is easy for a person can still be hard for this policy.

## Method

Completions are i.i.d. given the prompt, so the pooled ICC targets ρ = Var(π_g) / (μ(1 − μ)), where μ is the overall error rate. Var(π_g) is split by conditioning on the solve rate:

| Component | Formula | What it captures |
|---|---|---|
| Difficulty at the common format rate | f\*² · Var(s) | Solve rates vary while every prompt has the pooled format-failure rate f\* = μ / E[s] |
| Format rate that changes with difficulty | Var(E[π \| s]) − f\*² · Var(s) | Harder and easier prompts having systematically different format failure |
| **Explained by solve rate** | Var(E[π \| s]) | The sum of the two rows above |
| **Format variation at a given difficulty** | Var(π) − Var(E[π \| s]) | Prompts with the same solve rate but different format failure |

The opposite counterfactual, "give every prompt the same solve rate and keep its format", cannot be estimated. More than half the prompts (26,958) have no accepted answers, so their format failure is never observed.

E[π | s] is estimated as the projection of π onto polynomials in s up to degree 4, the highest degree for which every moment involved can be estimated from 8 completions. Every moment has an exact unbiased estimator from each group's counts of accepted answers and errors, so the binomial noise of 8 samples is removed without splitting samples or shrinking estimates. Intervals come from 2,000 resamples of whole groups.

A polynomial projection captures only part of Var(E[π | s]), so the solve-rate term is a **lower bound**; any shortfall moves into the format term.

**Validation.** On 400,000 synthetic prompts with a planted joint distribution of solve rate and format failure, the estimator recovered every component to within 0.0005. The planted solve-rate term is the exact Var(E[π | s]), computed from the known E[f | s], not a polynomial fit:

| Quantity | Planted | Estimated |
|---|---:|---:|
| ρ | 0.4022 | 0.4022 |
| Difficulty at the common format rate | 0.0397 | 0.0399 |
| Explained by solve rate | 0.0277 | 0.0272 |
| Format variation at a given difficulty | 0.3745 | 0.3750 |

When format failure was set constant (f = 0.1), so that only difficulty could create correlation, the estimator attributed 0.0419 of the planted 0.0414 to the solve rate.

The planted E[π | s] above is quadratic in s, which suits the projection. With shapes that are not smooth, the projection underestimates the solve-rate term:

| Planted E[π \| s] | ρ | True solve-rate term | Estimate, d = 4 | Estimate, d = 3 |
|---|---:|---:|---:|---:|
| Step at s = 0.5 | 0.315 | 0.0356 | 0.0268 | 0.0264 |
| Step at s = 0.9 | 0.628 | 0.2544 | 0.2068 | 0.1942 |
| Spike near s = 0 | 0.386 | 0.0148 | 0.0134 | 0.0134 |
| Band 0.4 < s < 0.6 | 0.379 | 0.2004 | 0.1083 | 0.0680 |

In the step and band cases the estimate is still rising from d = 3 to d = 4. The spike case is flat across d but 10% low. The real data are flat across d (0.0174, 0.0174, 0.0175), which argues against a large shortfall but does not prove there is none.

**Simulation noise.** Repeating the smooth and constant-format scenarios 20 times (`--selftest --reps 20`, output in `results/selftest_output.txt`), a single run's error has a standard deviation of 0.0005 for the solve-rate term (0.0002 with constant format) and 0.0015 for ρ. The mean error is within ±0.0001 of zero for every component, so the gaps above are Monte Carlo noise, not bias.

**Fixed reference.** The paper's indicator picks FLEX or LOOSE per group, so a completion's error can depend on its siblings. Using LOOSE as the reference for every group (`--reference loose`, output in `results/difficulty_decomposition_loose_ref.json`) removes that dependence. It gives ρ = 0.502 [0.481, 0.524], of which the solve rate explains 0.0150 (3.0%), stable across degrees (0.0099, 0.0149, 0.0150, 0.0150). Among groups with at least 4 accepted answers, 93.9% have no rejections, 3.6% have all rejected and 2.6% are mixed. The per-group reference choice does not drive the result. On the real corpus, the moment estimate of ρ (0.5140) agrees with the paper's one-way ANOVA ICC (0.514). This checks the implementation, not the i.i.d. assumption, since both are built from pairs of errors within a group. Under the paper's per-group reference, the moment formulas estimate averages over pairs and tuples of distinct completions in a group; they are exactly unbiased moments of s and π only under a fixed reference such as LOOSE.

## Result

| Component | Contribution to ρ [95% interval] | Share of ρ |
|---|---:|---:|
| Difficulty at the common format rate | 0.0270 [0.0254, 0.0285] | 5.2% |
| Format rate that changes with difficulty | −0.0095 [−0.0105, −0.0068] | −1.8% |
| **Explained by solve rate** | **0.0175 [0.0157, 0.0207]** | **3.4%** |
| **Residual after the solve-rate projection** | **0.4965 [0.4763, 0.5155]** | **96.6%** |
| Total ρ | 0.5140 [0.4938, 0.5333] | 100% |

The solve-rate contribution is stable across polynomial degree: 0.0142 for a linear fit, 0.0174 for quadratic, and 0.0175 for degree 4.

The middle row is negative because harder prompts have more fragile formats. Pooled over groups with the same number of accepted answers, format failure falls from 11.3% in groups with one accepted answer to 3.6% in groups with all eight accepted. A higher failure rate on prompts where few answers are accepted compresses the spread of error rates, which slightly reduces the correlation that solve rate alone would produce. So there is a real link between difficulty and format, but it is small on the scale of ρ.

## Why difficulty can contribute so little

The paper's error requires a correct answer and a format failure. Because Var(s) ≤ s̄(1 − s̄), the difficulty term has an upper bound that depends only on averages:

$$\rho_{\text{difficulty}}=\frac{f^{*2}\operatorname{Var}(s)}{\mu(1-\mu)}\;\le\;\frac{f^*(1-\bar s)}{1-\mu}.$$

With a pooled format-failure rate of f\* = 5.5% and a mean solve rate of s̄ = 26%, this bound is **0.041**. Even if every prompt were either always solved or never solved, difficulty could add at most 0.041 to a correlation of 0.514. A large ρ needs large between-prompt variance in format failure, which is what the data show.

## Where the correlation comes from

Format failure is close to all-or-nothing for each prompt. Among the 13,063 groups where the reference accepted at least 4 of 8 answers:

| Format failure in the group | Groups | Share |
|---|---:|---:|
| None of the accepted answers rejected by STRICT | 12,085 | 92.5% |
| Some but not all rejected | 488 | 3.7% |
| **Every accepted answer rejected** | **490** | **3.8%** |

These are observed proportions, and a prompt with an intermediate failure probability can show no rejections by chance (with f = 0.1 and four accepted answers, the chance is 0.66). The true f can be checked directly. Given a ≥ 2, x(a − x)/(a(a − 1)) is an unbiased estimate of f(1 − f) (`format_failure_population` in the JSON):

| Reference | Groups | Mean f | Mean f(1 − f) | ICC of format failure | Prompts with 0.1 ≤ f ≤ 0.9 (Markov bound) |
|---|---:|---:|---:|---:|---:|
| Paper's, a ≥ 2 | 17,957 | 0.062 | 0.0062 | 0.893 | ≤ 6.9% |
| Paper's, a ≥ 4 | 13,063 | 0.050 | 0.0068 | 0.857 | ≤ 7.5% |
| Fixed LOOSE, a ≥ 2 | 17,902 | 0.056 | 0.0044 | 0.918 | ≤ 4.9% |
| Fixed LOOSE, a ≥ 4 | 12,969 | 0.043 | 0.0044 | 0.893 | ≤ 4.9% |

Most of the variance of format failure lies between prompts, so the all-or-nothing pattern is a property of the prompts, not of small samples. The estimate is exactly unbiased under the fixed LOOSE reference, where accepted answers fail independently given the prompt.

These randomly drawn examples, all from groups where STRICT rejected every accepted answer, show the mechanism. The policy settles on one rendering of the correct value, and that rendering doesn't match the gold string character for character:

| Gold answer | Most common model answer |
|---|---|
| `\dfrac{1}{6}` | `\frac{1}{6}` (8 of 8) |
| `\dfrac{13}{51}` | `\frac{13}{51}` (7 of 8) |
| `\dfrac{\pi}{6}` | `\frac{\pi}{6}` |
| `6 \pi` | `6\pi` (7 of 8) |
| `\left[-3,-\frac{4}{3}\right)` | `[-3, -\frac{4}{3})` (6 of 8) |

The correlation therefore comes from a mismatch between the gold answer's rendering and the policy's habitual rendering, which is fixed for each prompt. When the reference accepts a completion, strict's verdict depends almost entirely on the gold string and the policy's usual rendering, not on which completion was drawn. That is why the paper's correlation follows its answer-form categories.

## By source and by reference

| Subset | Groups | ρ | Explained by solve rate [95% interval] | Share |
|---|---:|---:|---:|---:|
| DeepMath | 34,895 | 0.409 | 0.032 [0.022, 0.043] | 7.7% |
| GSM8K | 7,473 | 0.431 | 0.002 [0.001, 0.004] | 0.4% |
| MATH | 7,496 | 0.710 | 0.025 [−0.004, 0.069] | 3.5% |
| FLEX reference | 10,081 | 0.660 | 0.002 [0.002, 0.004] | 0.3% |
| LOOSE reference | 39,783 | 0.450 | 0.027 [0.008, 0.049] | 5.9% |

Difficulty explains less than 8% of ρ in every subset. MATH has the highest ρ. That fits its gold answers being written in LaTeX such as `\dfrac`, but this was not tested directly. In the LOOSE subset the degree-3 and degree-4 projections are unstable (degree 2 gives 0.043 and degree 3 gives −0.014), so its interval is wide. The pooled estimate and the other subsets are stable across degrees.

## Relation to the three-prompt pilot

The report cites the [three-prompt pilot](three-prompt-icc-report.md) only as a small supporting check. Its between-prompt split (69% to solve rate) rests on only three prompts, so it says nothing general. It does support one claim directly: each prompt's own ICC was near zero (0.0045, 0.0108 and −0.0025 for STRICT, every interval containing zero), measured against human-checked correctness labels. That is what Proposition 1 predicts for i.i.d. completions scored by a deterministic verifier. Across the 49,864-prompt pool, gold answers are written in many different ways, and that format variation dominates.

## Caveats

- **Difficulty is relative to the reference verifier.** A correct answer that LOOSE or FLEX cannot match counts as unsolved, and FLEX accepts some wrong answers. Both shift s, but a missed correct answer also never enters π, so the direction of the resulting bias in the 3.4% is not determined. A stronger equivalence checker (symbolic equality) or a few hundred hand-labelled groups would measure it.
- **The decomposition is for the paper's error proxy.** It is not error measured against human correctness labels. It answers how much of the paper's reported ρ is difficulty, which is the question the paper leaves open.
- **The residual is prompt-level.** It covers both how the gold answer is written and the policy's rendering habits for that prompt. The examples above suggest the gold answer's rendering does most of the work. Testing that directly with a gold-form covariate, which is fixed before any sampling, is the natural next step.
- **There is no within-prompt dependence to remove.** The decomposition assumes completions are i.i.d. given the prompt. That holds by construction for independent sampling with a deterministic verifier, and the fixed-prompt pilot measured within-prompt ICCs near zero.

## Implications

1. The paper's concern holds in a different form. Errors are not cancelled by averaging over 8 completions, but the reason is a fixed bias for each prompt, not correlated noise. For about 1 in 27 well-solved prompts (490 of 13,063), every correct answer is rejected.
2. The fix suggested by this mechanism is to normalise the gold answer and the completion (for example `\dfrac` → `\frac` and removing spaces), as LOOSE already does. Decorrelating completions or ensembling verifiers would not remove an error that depends only on the prompt's gold string.
3. The Kish effective sample size of 1.74 describes repeated measurement of a fixed prompt-level bias. It does not mean that 8 completions carry the information of 1.74 independent samples about the policy.

## Reproducing these numbers

```bash
python src/rule_verify.py --rollouts data/grpo_groups --out_dir outputs/verdicts_full
python src/decompose_difficulty.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/difficulty_decomposition.json
python src/decompose_difficulty.py --selftest
# or, without the rollouts, from the published count table:
python src/decompose_difficulty.py --counts results/prompt_counts.csv.gz \
    --out results/difficulty_decomposition.json
```

The decomposition takes about 7 seconds once the verdicts exist.
