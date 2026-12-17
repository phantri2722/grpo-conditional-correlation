# grpo-conditional-correlation

How much of the within-group verifier-error correlation in GRPO rollouts comes from prompt difficulty, and how much from answer format?

Xin (2026), [*Are Verifier Errors Independent Within a GRPO Group?*](https://arxiv.org/abs/2609.06386), reports a pooled within-group error correlation of ρ = 0.530 for Qwen2.5-1.5B with k = 8, and leaves open whether it reflects shared difficulty or shared format. This repository reproduces that result on 49,864 groups and decomposes it:

- Differences in solve rate explain about **3.4%** of ρ. This is a lower bound, stable across projection degrees.
- The remaining **96.6%** is not explained by the solve-rate projection. Format failure is nearly all-or-nothing per prompt: at most 7.5% of well-solved prompts have a true failure probability between 0.1 and 0.9.
- Two string conventions, spaces and `\dfrac`, account for **84%** of the between-prompt error variance.

The report is in [`report/main.tex`](report/main.tex) (English) and [`report/main_vi.tex`](report/main_vi.tex) (Vietnamese).

## Setup

```bash
pip install -r requirements.txt            # analysis: numpy only
pip install -r requirements-sampling.txt   # only to regenerate rollouts (CUDA GPU)
```

## Data

| File | What it is | How to get it |
|---|---|---|
| `data/prompts_50k.jsonl` | Prompt pool of 49,864 prompts (34,895 DeepMath, 7,496 MATH, 7,473 GSM8K) with gold answers | From the original study's repository: [ethxin0011/rlvr_group_correlation](https://github.com/ethxin0011/rlvr_group_correlation) |
| `data/grpo_groups/*.jsonl` | 49,864 groups of 8 completions (~700 MB, 25 shards) | Not published; available on request (see below), or regenerate with step 1 |

`data/` is not committed. The rollouts used in the report are not published. To get them, email phantranquangtri1990@gmail.com.

Per-prompt verdict counts are published instead: [`results/prompt_counts.csv.gz`](results/prompt_counts.csv.gz) (0.9 MB, no completion text). Each row is one of the 49,864 groups, in corpus order, with its `group_id`, `prompt_id`, `source`, the original study's per-group reference, accepted and error counts under that reference (`a_paper`, `x_paper`) and under a fixed LOOSE reference (`a_loose`, `x_loose`), and the error count under each of the 78 normalisation configurations of step 5 (`x_<side>_<rules>`). The column definitions are in [`src/export_counts.py`](src/export_counts.py). Without the rollouts, steps 4–6 can be run from this table (see "From the count table" below) and give the same numbers. Regenerating them with step 1 gives a corpus from the same prompts and settings, but its numbers may differ slightly from the report's (see below).

## Pipeline

All commands run from the repository root. Steps 2–6 need only numpy; bootstrap seeds are fixed, so they reproduce the reported numbers exactly from the same rollouts. Step 1 uses vLLM. Even with a fixed seed, its output can differ across GPUs and library versions, so exact numbers need the original rollouts, which are available by email on request.

**1. Sample rollouts** (original study's script, written for one T4 GPU in float16):

```bash
python src/generate.py --prompts data/prompts_50k.jsonl --out_dir data/grpo_groups \
    --model Qwen/Qwen2.5-1.5B-Instruct --model_tag qwen25-1p5b \
    --k 8 --temperature 0.9 --top_p 0.95 --max_tokens 640 --seed 20260904
```

**2. Score every completion with the four rule verifiers** (STRICT, LOOSE, NUMERIC, FLEX):

```bash
python src/rule_verify.py --rollouts data/grpo_groups --out_dir outputs/verdicts_full
```

**3. Reproduce the original study's Tables 1–3** (report Tables II–III):

```bash
python src/reproduce_paper.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/reproduction.json
```

**4. Decompose ρ into solve-rate and format parts** (report Tables I and IV, Figs. 1–2, Section V):

```bash
python src/decompose_difficulty.py --selftest --reps 20 > results/selftest_output.txt
python src/decompose_difficulty.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/difficulty_decomposition.json
python src/decompose_difficulty.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --reference loose \
    --out results/difficulty_decomposition_loose_ref.json
```

**5. Normalisation-rule ablation** (report Table VI):

```bash
python src/normalisation_ablation.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/normalisation_ablation.json
```

**Export the count table** (needs the verdicts and rollouts):

```bash
python src/export_counts.py --verdicts outputs/verdicts_full \
    --rollouts data/grpo_groups --out results/prompt_counts.csv.gz
```

**6. Figure data and the report:**

```bash
python src/report_figures.py --verdicts outputs/verdicts_full \
    --decomposition results/difficulty_decomposition.json --out_dir report/figures
cd report
latexmk -pdf main.tex          # English, pdfLaTeX
latexmk -xelatex main_vi.tex   # Vietnamese, XeLaTeX
```

**From the count table.** Without the rollouts, these commands reproduce report Tables IV and VI and Figs. 1–2 exactly. The ablation then omits the three outputs that need answer text: rule prevalence, residual answer pairs and new false acceptances.

```bash
python src/decompose_difficulty.py --counts results/prompt_counts.csv.gz \
    --out results/difficulty_decomposition.json
python src/decompose_difficulty.py --counts results/prompt_counts.csv.gz --reference loose \
    --out results/difficulty_decomposition_loose_ref.json
python src/normalisation_ablation.py --counts results/prompt_counts.csv.gz \
    --out results/normalisation_ablation_from_counts.json
python src/report_figures.py --counts results/prompt_counts.csv.gz \
    --decomposition results/difficulty_decomposition.json --out_dir report/figures
```

Each step's output has a written explanation in `results/`:
- `reproduction-report.md`
- `difficulty-decomposition-report.md`
- `normalisation-ablation-report.md`

## Source files

| File | Origin | Role |
|---|---|---|
| `src/generate.py` | Original study | Rollout sampling with vLLM |
| `src/extract.py` | Original study | Answer extraction and surface-form categories |
| `src/rule_verify.py` | Original study | The four rule verifiers |
| `src/pilot_gate.py` | Original study | Error indicator, one-way ANOVA ICC, bootstrap |
| `src/reproduce_paper.py` | This work | Reproduction of the original tables |
| `src/decompose_difficulty.py` | This work | Unbiased moment estimates, decomposition, simulation checks |
| `src/normalisation_ablation.py` | This work | Shapley attribution over 64 normalisation-rule subsets |
| `src/report_figures.py` | This work | Data files for the report's figures |
| `src/export_counts.py` | This work | Per-prompt count table (`results/prompt_counts.csv.gz`) |
| `src/run_correlation.py`, `src/compare_correlation.py`, `src/verifier_icc.py`, `notebooks/` | Pilot | Early three-prompt pilot (`results/three-prompt-icc-report.md`); the report cites only its within-prompt ICCs, as a small supporting check |
