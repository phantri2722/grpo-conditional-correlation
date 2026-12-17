# Why pooled ICC cannot separate prompt difficulty from answer format

## 1. Setup

Let $e_{gi}\in\{0,1\}$ be the verifier error on completion $i$ of group $g$ ($i=1,\dots,k$). Define the **prompt-level error rate**

$$\pi_g = P(e_{gi}=1 \mid \text{prompt } g),$$

a random variable across prompts with mean $\mu=\mathbb E[\pi_g]$ and variance $\sigma_\pi^2$.

The paper's $\rho_{\text{cat}}$ is a one-way ANOVA ICC. Its population target is the marginal correlation

$$\rho_{\text{marg}}=\frac{\operatorname{Cov}(e_{gi},e_{gj})}{\operatorname{Var}(e_{gi})},\qquad i\neq j,$$

with the expectation taken over prompts and samples.

## 2. Decomposition of the pooled correlation

Apply the law of total covariance, conditioning on the prompt:

$$\operatorname{Cov}(e_{gi},e_{gj})=\underbrace{\operatorname{Cov}\big(\mathbb E[e_{gi}\mid g],\,\mathbb E[e_{gj}\mid g]\big)}_{=\;\operatorname{Var}(\pi_g)=\sigma_\pi^2}+\underbrace{\mathbb E\big[\operatorname{Cov}(e_{gi},e_{gj}\mid g)\big]}_{\equiv\;\bar c}.$$

The total variance is $\operatorname{Var}(e)=\mu(1-\mu)=\mathbb E[\pi_g(1-\pi_g)]+\sigma_\pi^2$. Therefore

$$\boxed{\;\rho_{\text{marg}}=\underbrace{\frac{\sigma_\pi^2}{\mu(1-\mu)}}_{\rho_{\text{between}}}+\underbrace{\frac{\bar c}{\mu(1-\mu)}}_{\rho_{\text{within}}}\;}$$

Equivalently, with $\rho_w=\bar c/\mathbb E[\pi_g(1-\pi_g)]$ the conditional (given-prompt) ICC:

$$\rho_{\text{marg}}=\rho_{\text{between}}+(1-\rho_{\text{between}})\,\rho_w .$$

So $\rho_{\text{marg}}>0$ does not imply conditional dependence. If $\rho_w=0$, then $\rho_{\text{marg}}=\sigma_\pi^2/(\mu(1-\mu))$, which is positive whenever error rates vary across prompts.

The Kish quantity inherits the same ambiguity: $n_{\text{eff}}=k/(1+(k-1)\rho_{\text{marg}})$. For $k=8,\ \rho=0.53$ this gives $8/4.71=1.70$, as in the paper.

## 3. A stronger point: with i.i.d. sampling, $\rho_w=0$ by construction

The $k$ rollouts are i.i.d. draws from the policy given the prompt, and the verifier is a deterministic function of the completion. Hence $e_{g1},\dots,e_{gk}$ are conditionally i.i.d. Bernoulli$(\pi_g)$ given the prompt, so $\bar c=0$ exactly and

$$\rho_{\text{marg}}=\frac{\operatorname{Var}(\pi_g)}{\mu(1-\mu)}.$$

Shared answer form can only enter through $\pi_g$. It is a prompt-level property (the policy's format distribution for that prompt), not a within-prompt dependence mechanism. Prompt difficulty and answer format therefore both live inside $\operatorname{Var}(\pi_g)$, which is what the pooled ICC measures.

**Illustration.** If $\pi_g\sim\text{Beta}(a,b)$ and errors are i.i.d. given $\pi_g$ (a beta-binomial), then $\rho=1/(a+b+1)$. The paper's $\rho=0.53$ corresponds to $a+b\approx0.89$. That is a nearly bimodal prompt-level error rate, produced with zero conditional dependence and no format effect at all.

## 4. Where format and difficulty mix inside $\pi_g$

Let $C_{gi}\in\{0,1\}$ be true correctness and $F_{gi}$ the answer form. Let $s_g=P(C=1\mid g)$ be the prompt's solve rate (difficulty), and define

$$\text{FN}_g=P(e=1\mid C=1,g),\qquad \text{FP}_g=P(e=1\mid C=0,g).$$

Both depend on the prompt's format distribution $\varphi_g(f)$:

$$\text{FN}_g=\sum_f \varphi_g(f\mid C{=}1)\,q(f,1),\qquad \text{FP}_g=\sum_f \varphi_g(f\mid C{=}0)\,q(f,0),$$

where $q(f,c)$ is the verifier's error rate for form $f$ and truth $c$. Then

$$\pi_g=\text{FP}_g+s_g\,\Delta_g,\qquad \Delta_g=\text{FN}_g-\text{FP}_g .$$

Taking variances:

$$\sigma_\pi^2=\underbrace{\operatorname{Var}(\text{FP}_g)}_{\text{format}}+\underbrace{\operatorname{Var}(s_g\Delta_g)}_{\text{difficulty × format}}+2\underbrace{\operatorname{Cov}(\text{FP}_g,\,s_g\Delta_g)}_{\text{format–difficulty covariance}}.$$

Two consequences:

- **Format and difficulty are generally confounded.** Hard prompts tend to have symbolic, fractional or radical answers (large $\operatorname{Cov}(s_g,\varphi_g)$), and those are the forms with large $q$. The cross term is nonzero, so no unique additive split exists.
- **The pooled ICC mixes the two.** Even holding format fixed, $\operatorname{Var}(s_g)$ contributes. Even holding difficulty fixed, variation in $\varphi_g$ contributes.

## 5. Why the category-stratified ICC does not fix it

With $c$ the primary category of a group, the law of total variance gives

$$\sigma_\pi^2=\underbrace{\mathbb E_c\big[\operatorname{Var}(\pi_g\mid c)\big]}_{\text{within-category}}+\underbrace{\operatorname{Var}_c\big(\mu_c\big)}_{\text{between-category}},\qquad \mu_c=\mathbb E[\pi_g\mid c].$$

Table 2 reports

$$\rho_c=\frac{\operatorname{Var}(\pi_g\mid c)}{\mu_c(1-\mu_c)} .$$

Conditioning on $c$ removes only the between-category term. The within-category $\operatorname{Var}(\pi_g\mid c)$ still contains prompt difficulty, such as easy vs. hard fractions, plus within-category format variation. Two further issues:

- If $c$ is derived from the completions' own answers, it is a post-treatment variable (a function of $\varphi_g$ and $C$), so conditioning on it does not cleanly isolate "format".
- $\rho_c$ is a ratio to $\mu_c(1-\mu_c)$. Categories with extreme $\mu_c$ can show near-zero $\rho_c$ simply because the error indicator is almost constant, not because format has no effect.

## 6. What would separate the contributions

Two estimands would be needed:

1. **Difficulty-adjusted ICC.** Estimate $\sigma_\pi^2$ within strata of $s_g$ (e.g., bins of gold-correctness rate under human labels). Then $\rho\mid s_g$ isolates the format contribution plus the interaction.
2. **Format-adjusted ICC.** Stratify on $\varphi_g$ (the group's format mix), or use a variance-components model, $\text{logit}\,\pi_g=\beta_0+u_g^{\text{diff}}+u_g^{\text{format}}$, with random effects estimated jointly. Report the covariance between them rather than forcing an additive split.

Also note that the GRPO advantage $a_i=(r_i-\bar r)/(\text{sd}(r)+\epsilon)$ subtracts the group mean, so the between-prompt level $\pi_g$ cancels in the numerator. What reaches the gradient is the within-group variance $\pi_g(1-\pi_g)$ (and degeneracy when it is 0). That is why the 6.5× degeneracy gap is also explained by the $\sigma_\pi^2$ term alone, which is the paper's own caveat in §4.5.