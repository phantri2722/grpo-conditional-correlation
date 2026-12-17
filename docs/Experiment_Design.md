# Experiment design: separating prompt difficulty from answer format

## 0. Reframing the question

Since the completions are i.i.d. given the prompt, all dependence runs through $\pi_g$. The experiment therefore has to attribute $\operatorname{Var}(\pi_g)$ to two sources: difficulty ($s_g$, the prompt's solve rate) and format ($\varphi_g$, the policy's answer-form distribution for that prompt).

Two complications shape the design:

1. **"Format" has two parts.** *Intrinsic answer type* (integer, fraction, radical, interval) is fixed by the gold answer and is inherently entangled with difficulty. *Surface rendering* (`\frac` vs `\dfrac`, units, trailing period) is manipulable. Only the second can be separated cleanly.
2. **The error indicator needs ground truth.** Define $e_{gi}=\mathbb 1[V(x_{gi})\neq C_{gi}]$, where $C$ is true correctness. The paper's human labels were stratified at the trace level, which breaks the group structure. You need $C$ for all $k$ completions of each sampled prompt.

For a verifier with $\text{FP}\approx0$ (e.g. STRICT), errors can only occur on correct answers, so

$$\pi_g\approx s_g\cdot f_g,\qquad f_g=P(e=1\mid C=1,g),$$

which gives a natural split: $s_g$ is difficulty and $f_g$ is format failure.

## 1. Design A: measure the two ingredients separately (observational)

**Data.** Re-sample $k=16$ (or 32) per prompt. Use 8 rollouts to estimate $\hat s_g,\hat f_g$ and the other 8 to measure errors. This avoids the mechanical coupling that arises when the same realized $C$ is used both to define difficulty and to compute $e$.

**Estimands.**
- $\rho_s$ = ICC of $C_{gi}$ across groups. It is verifier-free and measures pure difficulty clustering.
- $\rho_f$ = ICC of $e_{gi}$ restricted to $C=1$ completions, using groups with at least 2 correct. It measures clustering of format failure given correctness, so difficulty enters only through selection.

**Counterfactual-permutation decomposition.** Using empirical-Bayes-shrunk $\hat s_g,\hat f_g$ (to avoid inflating variance with binomial noise), compute:

| Quantity | Construction |
|---|---|
| $V_{\text{diff}}$ | $\operatorname{Var}(s_g f_{\sigma(g)})$, with $f$ permuted across prompts |
| $V_{\text{fmt}}$ | $\operatorname{Var}(s_{\sigma(g)} f_g)$, with $s$ permuted across prompts |
| $V_{\text{joint}}$ | $\operatorname{Var}(s_g f_g)$, the observed value |
| Interaction/covariance | $V_{\text{joint}}-V_{\text{diff}}-V_{\text{fmt}}$ |

Report all four. Do not force them to sum to 100% with a single split. If hard prompts systematically have fragile formats, the covariance term will be large, and that is itself a finding.

**Prompt-level format covariate.** Use the *gold answer's* form category, which is determined before sampling, instead of the completion-derived category. This removes the post-treatment problem flagged in §5.

**Model.** Fit nested multilevel logits on $e_{gi}$:

- $M_0$: random intercept $u_g$ only, giving $\sigma^2_{u,0}$
- $M_1$: add difficulty covariates (held-out solve rate, MATH level, DeepMath difficulty)
- $M_2$: add gold-form category and answer length
- $M_3$: both, plus interaction

The proportional reduction in $\sigma_u^2$ from $M_0\to M_1$, $M_0\to M_2$, and $M_1\to M_3$ versus $M_2\to M_3$ gives unique and shared contributions (commonality analysis). Average over orderings (Shapley) to remove order dependence.

## 2. Design B: intervene on rendering with certified rewrites

Hold every completion's mathematical content, and therefore $C_{gi}$ and $s_g$, fixed. Change only the surface form, using the certified-equivalence rewrites from Xin (2026).

| Arm | Manipulation | What remains in $\operatorname{Var}(\pi_g)$ |
|---|---|---|
| B0 Native | none | everything |
| B1 Canonicalized | re-render every correct answer to the form the verifier handles | $f_g\approx0$, so the residual is FP only, which bounds how much error is format-independent |
| B2 Format-randomized | re-render each correct answer by drawing a form i.i.d. from a global distribution, independent of $g$, within answer-type strata | $f_g\to\bar f$ (constant), so $\pi_g=s_g\bar f$ and $\rho_{B2}=\bar f^2\operatorname{Var}(s)/(\mu(1-\mu))$ is **difficulty-only** |
| B3 Difficulty-fixed | restrict to a narrow $\hat s$ bin (held-out estimate) and keep native format | $\operatorname{Var}(s\mid\text{bin})\approx0$, so the residual is **format-only** |

Then $\rho_{B0}-\rho_{B2}$ is the format-attributable part and $\rho_{B0}-\rho_{B3}$ is the difficulty-attributable part. Check the manipulation: B2 should have near-zero between-prompt variance in $\hat f_g$, and B3 near-zero in $\hat s_g$.

**Limitation.** Rewrites are only available within an answer type, so the intrinsic-type contribution stays inside "difficulty." Say so explicitly.

## 3. Design C: intervene on the policy with format instructions (crossed design)

Take problems with non-integer answers that admit several equivalent renderings. Prompt each problem under several instruction conditions $c$ ("as a decimal", "as a reduced fraction in `\boxed{}`", "in simplest radical form", ...). This is a **problem × instruction** crossed design with $k$ rollouts per cell.

Fit the crossed random-effects model

$$\text{logit}\,P(e_{pci}=1)=\beta_c+u_p+v_{pc},$$

where $u_p$ is problem-level (difficulty plus intrinsic type) and $v_{pc}$ is the problem×instruction effect (format). The instruction varies format while the underlying problem is fixed, so $\operatorname{Var}(v)$ is a causal format component and $\operatorname{Var}(u)$ is the problem-intrinsic one.

**Manipulation check.** Instructions can change solve rate (decimals may be harder). Estimate $s_{pc}$ per cell and include it as a covariate, or report $\operatorname{Var}(v)$ with and without that adjustment.

## 4. Controls and pitfalls

- **Validate the estimator on synthetic data first.** Simulate from a known generative model, such as beta-binomial with chosen $\operatorname{Var}(s)$, $\operatorname{Var}(f)$ and covariance, and confirm Designs A–C recover the planted components.
- **Sanity-check $\rho_w=0$.** On a subset, sample $k=64$ and test within-prompt dispersion against Binomial$(\hat\pi_g)$. Any excess dispersion points to a sampling artifact (shared seeds, batch effects), not to real conditional dependence.
- **Scale.** Report ICCs on both the observed scale and the latent logit scale. Near-constant error indicators in extreme categories deflate observed-scale $\rho_c$.
- **Resampling.** Bootstrap by prompt, not by completion.
- **Power.** Per-category contrasts need roughly the paper's $n\ge100$ prompts. Add pre-registered bins and thresholds so the stability rule isn't chosen post hoc.
- **FN and FP separately.** Report the decomposition per verifier, since the $\pi_g\approx s_gf_g$ simplification only holds when FP is near zero.

## 5. What each outcome would mean

| Result | Interpretation |
|---|---|
| $\rho_{B2}\approx\rho_{B0}$ | Pooled correlation is mostly difficulty; format adds little |
| $\rho_{B3}\approx\rho_{B0}$ | Format dominates even at fixed difficulty |
| $\operatorname{Var}(v)\gg0$ in Design C | Format instruction causally clusters errors, independent of problem |
| Large covariance term in Design A | Difficulty and format are inseparable in practice, so no additive split should be claimed |