# v1.0 results

This is the running record of the v1.0 benchmark results. It compares five RL
algorithms (GRPO, Dr.GRPO, GSPO, DAPO, CISPO) on the Qwen2.5-1.5B base model.
Read it to see how far the algorithms differ and where seed noise hides the
difference. It is a dated record: each section says when its runs were made.

Contents, three sweeps and two closing sections:

- [gsm8k v1](#gsm8k-v1-the-first-comparison-of-the-five-algorithms): the first
  comparison, trained on gsm8k
- [gsm8k v2](#gsm8k-v2-the-re-run-after-correctness-and-performance-fixes): the
  re-run after correctness and performance fixes
- [Math](#math-the-five-algorithms-trained-on-hendrycks-math): the same
  comparison, trained on Hendrycks MATH
- [How to reproduce](#how-to-reproduce)
- [Pending](#pending)

**Conventions.** These hold for all tables:

- Accuracy is measured with greedy decoding (T=0) on the full eval split.
- Each cell is the mean ± the sample std (ddof=1) across N=3 seeds
  {7, 13, 42}.
- Each rank (one trainer process per GPU) derives its seed as
  `cfg.seed + 1000*rank`, so two ranks cannot collide on a seed (see the
  trainer).
- All algorithms use `adaptive_sampling=True` and `temperature=0.7`.

**Words used.**

- gsm8k is a set of grade-school word problems. math500 is a set of harder
  competition problems.
- pass@K is the share of problems for which at least one of K sampled answers
  is correct.
- A group is the set of answers sampled for one problem. The RLOO family is
  the four algorithms other than GRPO. Their advantage scales with the raw
  spread of rewards in a group.
- pp means percentage points.

**Background: the 0.5B pilots.** The benchmark started with 0.5B on gsm8k and
moved to 1.5B after the pilots stalled. Qwen2.5-0.5B-base has a gsm8k pass@8
of about 0.53%, so a rollout group almost never contained a correct answer.
GRPO collapsed onto the format-reward plateau (~2% accuracy), where a model
earns only the reward for the answer format. The algorithms of the RLOO family
learned, but seed variance dominated the single-seed cells. The "best recipe"
of each algorithm that was carried into 1.5B comes from that regime and should
be read accordingly. 1.5B is the smallest base model in which correct rollouts
are common enough for group-relative advantages to carry signal.

## gsm8k v1: the first comparison of the five algorithms

This sweep is 5 algorithms × 3 seeds at 1.5B on gsm8k, run locally on 2×4090.
The set-up was Qwen2.5-1.5B base, LoRA r=16, max_new=192 (the limit of new
tokens per answer) and 200 steps. The models were trained on gsm8k and
evaluated on gsm8k and on math500, which is a probe of generalization. The
runs were made on 2026-06-09, in the wandb groups
`overnight-1.5b-gsm8k-20260609_0140_{algo}`.

![5-algorithm comparison](figures/v1_1.5b_gsm8k_5algo.png)

*How to read the figure. Left: gsm8k eval accuracy against the training step,
as mean ± std over 3 seeds. All five algorithms nearly overlap, and they cross
the base model's pass@8 (~27%) by step ~18. Right: the final accuracy as bars,
with the spread over seeds as error bars. The interval of every algorithm
overlaps the others. Regenerate the figure with `tools/plot_benchmark.py`.*

The table gives the final accuracy in percent on the two eval sets.

| Algorithm | gsm8k accuracy (mean ± std) | math500 accuracy (mean ± std, corrected) |
|---|---|---|
| DAPO | 72.50 ± 1.61 | 34.13 ± 2.27 |
| Dr.GRPO | 71.39 ± 0.36 | 38.07 ± 1.81 |
| GSPO | 71.14 ± 1.98 | 37.33 ± 2.25 |
| GRPO | 70.99 ± 1.55 | 35.87 ± 3.06 |
| CISPO | 70.10 ± 0.77 | 35.20 ± 3.61 |

> **math500 correction (2026-06-10).** The original eval verifier compared
> answers as floats only. It mis-scored the 35.4% of MATH-500 ground truths
> that are not plain numbers (fractions, radicals, intervals). The math500
> column that was first published showed 25-28%, an undercount of ~10pp.
> Commit `9f3027e` fixed this: evals now use the `is_correct` that the env
> owns, which takes the same math_verify path as the training rewards. The
> table above was recovered offline from the saved eval dumps with
> `tools/rescore_evals.py`, and no re-runs were needed. The gsm8k numbers were
> not affected (0 flips on re-score). The base pass@K references were always
> computed through the matcher of the training reward, and they remain valid.

Final gsm8k accuracy of each seed, in percent:

| Algorithm | seed 7 | seed 13 | seed 42 |
|---|---|---|---|
| GRPO | 69.3 | 71.3 | 72.3 |
| Dr.GRPO | 71.3 | 71.1 | 71.8 |
| GSPO | 70.9 | 69.3 | 73.2 |
| DAPO | 71.2 | 74.3 | 72.0 |
| CISPO | 69.2 | 70.5 | 70.6 |

**Base reference.** The untrained Qwen2.5-1.5B has gsm8k pass@1 = 5.08% and
pass@8 = 27.37%, and math500 pass@1 = 4.40% and pass@8 = 24.20%. Today
`vivace-eval --samples 8 --temperature 0.7 --top-p 0.95` measures pass@8, as `any`.

### Findings of gsm8k v1

1. **On gsm8k the five algorithms cannot be told apart.** They land in
   70.1-72.5%, with means within 2.4pp and seed error bars that overlap
   heavily. DAPO has the highest mean, but its ±1.61 overlaps every other
   algorithm. This inverts the 0.5B pilot, where GRPO collapsed to ~2%
   and the RLOO family finished ~40pp ahead. So the choice of algorithm
   dominates when the base model is below the capability threshold (0.5B),
   and it largely vanishes once the base model can produce correct rollouts
   (1.5B).

2. **GRPO trains normally at 1.5B.** It reaches 71.0% ± 1.5 and matches the
   RLOO family throughout, after collapsing at 0.5B. The mechanism at 0.5B was
   the following. With the base gsm8k pass@8 at 0.53%, almost no group
   contained both correct and wrong answers, so the spread within a group was
   only format jitter (~1e-3). GRPO's z-scored advantage
   `(r − mean)/(std + adv_eps)` is bounded (|adv| ≤ √(G−1)), but it rescales
   that jitter to unit magnitude. The noise groups therefore drove the policy
   at full weight onto the format plateau. RLOO's advantage scales with the
   raw spread. Swapping `adv_type` alone moved the accuracy from 1.1% to
   44.0%. At 1.5B (pass@8 = 27%) the groups carry real variance in
   correctness, and this path to collapse never opens.

3. **The gain is capability creation, not sampling-collapse.**
   Sampling-collapse would mean that RL only makes the greedy answer one that
   sampling from the base model already finds. But all RL runs reach ~71% on
   gsm8k, against a base pass@8 of 27.4%. RL produces ~44pp more correct
   greedy answers than 8-sample sampling from the base model reaches. The base
   model cannot reach these answers within 8 samples at any temperature. At
   0.5B the gap was the same: base pass@8 0.53%, RL 49%.

4. **RL on gsm8k generalizes to math500, beyond the ceiling of base
   sampling.** Models trained only on gsm8k reach 34-38% on math500, which is
   unseen and harder competition math. The base model reaches 4.40% greedy and
   a pass@8 of 24.2%. With the corrected verifier, the transfer clears the
   base model's 8-sample ceiling by 10-14pp. So RL on gsm8k creates capability
   on a harder held-out distribution and does not collapse sampling onto it.
   No algorithm separates: Dr.GRPO is highest at 38.1 ± 1.8, and the seed
   noise on math500 runs at ±1.8-3.6.

### Caveats of gsm8k v1

- There is a single training env (gsm8k). The Math sweep below separates only
  GRPO (−13pp), and the RLOO family stays within 2.7pp there.
- The runs have 200 steps and LoRA r=16. Full fine-tuning or longer training
  could spread the algorithms apart.
- math500 is an *eval-only* generalization probe here, not a training target.
- These are 1.5B numbers. In the 0.5B pilots the choice of algorithm separated
  the results by ~40pp and GRPO collapsed. In this run the algorithms
  converge. Together the two bracket the capability threshold of the base
  model as the variable that decides whether the choice of algorithm matters.
  The Math run probes the same question through the training distribution
  and not through the model, and there GRPO drops 13pp
  ([Math finding 4](#findings-of-the-math-sweep)).

## gsm8k v2: the re-run after correctness and performance fixes

This sweep repeats v1 at 1.5B on gsm8k, run locally on 2×4090. The protocol is
the same as in v1: the Qwen2.5-1.5B base model, LoRA r=16, max_new=192, 200
steps, 3 seeds. It was run on 2026-06-10, after a batch of fixes had landed:

- an eval verifier that the env owns
- a global token-norm for the token-level losses (DAPO/CISPO)
- gsm8k answers with comma-grouped digits
- the xmlcount fix (xmlcount is one of the format rewards)
- saving of the adapter weights
- a real vLLM sleep mode, with the colocated `gpu_memory_utilization` raised
  from 0.25 to 0.65
- the performance batch for training and eval: no_sync, LoRA-only sync, fused
  AdamW, eval generation in one call, and parallel math_verify

The wandb groups are `gsm8k-v2-20260610_1029_{algo}`. 18/18 runs finished
clean.

### Rollout top_p A/B test (pre-registered decision)

The training rollouts use `top_p=0.95`, which deviates from the 1.0 that is
standard in the papers. So the choice was tested first, in an A/B test. The
test used DAPO with ep=1 and 3 seeds per arm, paired by seed. Here ep is
`optim_epochs`, the number of optimizer passes over each batch. The wandb
groups are `topp-ab-dapo-1.5b-gsm8k-20260610_0210_tp{0.95,1.0}`.

Each row of the table is one arm, with its final gsm8k accuracy as mean ± std
and per seed.

| Arm | final gsm8k | per seed (7/13/42) |
|---|---|---|
| top_p=0.95 | 70.76 ± 1.07 | 69.5 / 71.3 / 71.4 |
| top_p=1.0 | 69.57 ± 0.05 | 69.6 / 69.5 / 69.6 |

0.95 is ahead on two of the three paired seeds: by +1.8pp at s13 and s42, with
a tie at s7 (the s stands for seed). It was therefore used for the full v2
sweep. With top_p=1.0 the result is nearly the same for every seed (±0.05).
The figure is `figures/topp_ab_dapo_1.5b_gsm8k.png`.

### Results of gsm8k v2

![v2 comparison](figures/v2_1.5b_gsm8k_5algo.png)

The table gives the final accuracy in percent on the two eval sets, and the
gsm8k accuracy of each seed.

| Algorithm | gsm8k accuracy (mean ± std) | math500 accuracy (mean ± std) | gsm8k per seed (7/13/42) |
|---|---|---|---|
| GSPO | 72.20 ± 0.39 | 36.87 ± 1.21 | 72.6 / 72.1 / 71.9 |
| CISPO | 72.02 ± 1.25 | 35.20 ± 1.06 | 70.7 / 72.1 / 73.2 |
| GRPO | 71.85 ± 0.46 | 35.40 ± 0.20 | 72.3 / 71.3 / 71.9 |
| DAPO (ep=2) | 70.68 ± 1.14 | 37.60 ± 1.78 | 70.7 / 69.5 / 71.8 |
| DAPO (ep=1) | 70.56 ± 0.83 | 35.47 ± 1.90 | 69.6 / 71.0 / 71.0 |
| Dr.GRPO | 70.33 ± 0.83 | 36.20 ± 3.34 | 69.4 / 70.8 / 70.8 |

### Findings of gsm8k v2

1. **GSPO leads, but the first three cannot be told apart.** GSPO has the
   highest gsm8k mean and the tightest spread over seeds (±0.39, with GRPO
   next at ±0.46). On math500 only DAPO with ep=2 (37.6) is slightly ahead of
   it (36.9). The top-3 (GSPO/CISPO/GRPO) remain statistically inseparable on
   gsm8k. The gap that is resolved is the one between the top-3 and
   DAPO/Dr.GRPO (~1.5pp). GSPO's rank in the middle of the pack in v1 lies
   within the same seed noise, and v1 also had the eval verifier issue on
   math500.

2. **More optimizer passes help DAPO on transfer.** DAPO ran with ep=1 in v1
   while all the other algorithms ran with ep=2. That `optim_epochs` value was
   inherited from a 0.5B pilot cell, from the regime in which seed variance
   dominated. An addendum of 3 seeds with ep=2
   (`gsm8k-v2-20260610_1029_dapo_ep2`) left gsm8k unchanged (70.68 vs 70.56).
   math500 improved on all three paired seeds (+2.8/+2.0/+1.6, mean +2.1), and
   this is the best math500 cell of the sweep. More optimization per batch
   improved transfer and not in-domain accuracy. The recipes now give DAPO
   ep=2 too (budget-matched).

3. **Clipping is inert.** With ep=1, DAPO's `clip_frac` ≡ 0 for a structural
   reason: at `optim_epochs=1` the ratio is exactly 1. With ep=2, DAPO's
   clip-higher touches ≤1.2% of the tokens of a step (mean ~0.4%), CISPO's
   IS-clip touches ≤1e-4, and GSPO clips 2 sequences in one seed. With 200
   steps, 192 tokens and near-saturation by step 50, this benchmark measures
   how well a recipe fits (LR, number of updates). It does not measure the
   long-horizon failure modes that those mechanisms target. Math (768 tokens)
   changes nothing here (DAPO ≤0.5%, CISPO/GSPO 0), and it separates only
   GRPO ([Math finding 4](#findings-of-the-math-sweep)).

4. **Two runs with the same seed differ by ~0.3pp.** Two DAPO runs with
   identical configs (`top_p=0.95`, s13) gave 71.3 in the A/B test and 71.0 in
   v2, because batched generation in vLLM is not deterministic. Differences
   under ~0.5pp cannot be resolved even at a fixed seed.

### Wall-clock time (validation of the performance fixes)

![v1 vs v2 wall-clock](figures/v1_vs_v2_wallclock.png)

The table gives the minutes per run in v1 and in v2, and the speedup.

| Algorithm | v1 min/run | v2 min/run | speedup |
|---|---|---|---|
| GRPO | 26.5 | 19.1 | 1.39× |
| Dr.GRPO | 25.6 | 17.6 | 1.46× |
| GSPO | 26.3 | 18.8 | 1.40× |
| DAPO (ep=1) | 22.0 | 15.0 | 1.47× |
| CISPO | 26.1 | 19.0 | 1.38× |

The breakdown per step is in `figures/v2_wallclock.png`:

- The rollout time was nearly halved, from ~2.8s to ~1.6s per step. The causes
  are the real sleep mode and the larger vLLM pool of 0.65.
- The train time changed by −20%, through no_sync, LoRA-only sync and fused
  AdamW.
- The gsm8k eval on the full split went from 27s to 5.1s.

DAPO's runs are shorter because they use ep=1, one optimizer pass per batch.
GRPO, GSPO and CISPO paid no accuracy cost (+0.9/+1.1/+1.9pp). DAPO dropped
from 72.5 to 70.6 and Dr.GRPO from 71.4 to 70.3 (see the caveats below).

### Caveats of gsm8k v2

- The accuracy differences between v1 and v2 mix the performance batch with
  fixes that change behaviour. The global token-norm changed the gradients of
  DAPO and CISPO. These are the two algorithms that moved ~2pp between the
  sweeps, in opposite directions. v2 is the table to use.
- The LR of each algorithm (GSPO 1e-4, GRPO/Dr.GRPO/DAPO 8e-5, CISPO 6e-5) was
  carried over from the 0.5B pilot picks, a regime that was later shown to be
  dominated by seed noise. GSPO's higher LR has a principled motivation:
  sequence-level ratios give gentler updates. But the ordering across
  algorithms should be read as "these recipes at these budgets", pending a
  proper LR sweep at 1.5B (cluster phase).
- The seed noise on math500 (±1.1-3.3) is still ~3× that of gsm8k. There, 3
  seeds resolve differences of ~2pp at best.

## Math: the five algorithms trained on Hendrycks MATH

This sweep is 5 algorithms × 3 seeds at 1.5B, run locally on 2×4090. The
set-up was the Qwen2.5-1.5B base model, LoRA r=16, training on Hendrycks MATH
(max_new=768, max_prompt=512) and 200 steps. The models were evaluated on
gsm8k, math500 and AIME 24/25/26, the AIME competition problems of three
years. The original pick was DAPO/CISPO/Dr.GRPO.
GSPO was added because of its gsm8k v2 result, and GRPO as the reference
algorithm. The runs were made on 2026-06-10/11. Their wandb groups are
`math-1.5b-20260610_1616_{gspo,dapo,cispo,dr_grpo,grpo}`. 15/15 runs finished
clean, at ~53 min per run. They ran colocated with real sleep at
`gpu_memory_utilization` 0.65. The earlier 0.22 setting predates sleep mode.

![Math comparison](figures/math_1.5b_math500_5algo.png)

The table gives accuracy in percent, as mean ± std over the seeds. The AIME
column gives the percentage for each of the three sets and, in parentheses,
the number of problems solved.

| Algorithm | math500 (in-domain) | gsm8k transfer* | AIME 24/25/26: % (n of 90) |
|---|---|---|---|
| CISPO | 54.87 ± 0.76 | 67.95 ± 3.60 | 2.2% (2) / 0.0% (0) / 3.3% (3) |
| GSPO | 54.73 ± 0.76 | 67.73 ± 2.14 | 5.6% (5) / 1.1% (1) / 1.1% (1) |
| Dr.GRPO | 54.07 ± 1.90 | 68.24 ± 1.30 | 4.4% (4) / 0.0% (0) / 2.2% (2) |
| DAPO (ep=2) | 52.20 ± 1.44 | 69.42 ± 1.43 | 3.3% (3) / 2.2% (2) / 0.0% (0) |
| GRPO | 40.87 ± 2.54 | 56.86 ± 2.57 | 0.0% (0) / 1.1% (1) / 1.1% (1) |

*The gsm8k transfer column is a re-evaluation of the saved adapters after the
runs, at a budget of 1024 tokens and with answer extraction that looks at the
boxed answer first (`tools/reeval_budget.py` of commit 28e35f8). The numbers
measured inside the runs carry the two eval artifacts of finding 3.

### Findings of the Math sweep

1. **Training on the harder distribution pays off.** Training on MATH moves
   math500 from ~35-37 (the gsm8k-trained models) to 52-55. That is +17pp,
   against a base pass@8 of 24.2. It costs ~4pp on gsm8k (from ~72 to ~68). If
   you can afford rollouts that are ~2.7× longer, train on the harder
   distribution.

2. **Within the RLOO family the choice of algorithm hardly matters.** The
   ordering reshuffles again and stays within ~2.7pp. CISPO and GSPO lead
   in-domain, both with ±0.76, the tightest spreads. DAPO is the last of the
   four in-domain and the highest on gsm8k transfer. Take this together with
   gsm8k v2, where GSPO was highest and DAPO/Dr.GRPO lowest. At budgets of
   1.5B, LoRA and 200 steps, the choice among the RLOO-style algorithms moves
   the results by ≲2pp around a mean that the recipe dominates. GRPO is the
   exception (finding 4).

3. **The gsm8k transfer numbers measured inside the runs carry two eval
   artifacts.** Their published range was 0-56%, with format rates of
   50-100%.
   - *Truncation.* Models trained on Math write long solutions. At the gsm8k
     eval budget of 256 tokens, 33-62% of the responses were capped before
     the answer. At 1024 tokens the cap rate is 0.2-0.8%.
   - *Format transfer.* The models answer gsm8k in the Math style: the full
     solution inside `<answer>`, ending in `\boxed{N}`. The gsm8k matcher,
     which expects the tag and a float, scores this as 0. For CISPO seed-7 the
     score was 0.0% inside the run and 71.95% when re-evaluated.

   Both artifacts only lower the scores. A budget A/B test on the 12 non-GRPO
   checkpoints showed that 512 and 1024 tokens differ by <0.2pp for three
   algorithms (+1.0 for DAPO). The eval wall-clock time is identical (~20-25
   s), because almost nothing reaches either cap.

4. **GRPO falls behind on MATH.**
   - *The deficit.* GRPO lands 13pp under the other four algorithms in-domain
     (40.9 vs ~54) and 12pp under them on transfer (56.9 vs ~68). The deficit
     reproduces on all three seeds (39.4/39.4/43.8).
   - *Where it shows.* The training reward barely shows it. The per-seed
     means are 0.88-0.98, against 1.03-1.13 for the RLOO family, and the
     per-step values swing by ±0.5. Length and gradients do show it. Every
     algorithm dips to ~215-380 tokens by step 50. Then the RLOO family grows
     back to 430-650, while GRPO ends at 272/263/461. GRPO's grad norm runs at
     3× that of Dr.GRPO (0.09-0.10 vs 0.03) and at 1.2-1.7× that of the
     others.
   - *Hypothesis: the 0.5B story one level up.* On MATH nearly every group has
     *some* spread, in length or format, but not every group has a split
     between solved and unsolved answers. GRPO's per-group z-score weights
     both kinds of group alike. Its `advantage_std` sits at its ceiling of
     1.008 on nearly every step (min 0.80), while Dr.GRPO's ranges over
     0.48-1.35 and tracks the real spread.
   - *Confound.* GRPO also runs with `kl_coef` 0.04 (Dr.GRPO 0, the rest
     0.01). There is no test yet at 1.5B on MATH that changes only `adv_type`.
   - *Conclusion.* gsm8k (pass@8 27%) lies above GRPO's operating threshold,
     and MATH at 1.5B does not. The threshold is a property of the training
     distribution as much as of the model. At these budgets, RLOO-style
     advantages (Dr.GRPO/GSPO/DAPO/CISPO) are the safer default when the solve
     rate of the base model on the training distribution is low.

5. **AIME is at the floor for greedy decoding at 1.5B.** The totals across the
   15 runs are aime24 14/450 (3.1%), aime25 4/450 (0.9%) and aime26 7/450
   (1.6%). aime24 is higher than both later years. That is consistent with
   leakage into the Qwen2.5 corpus *or* with an easier problem set. But the
   25 < 26 inversion breaks a clean gradient of contamination by recency. At
   these counts the signal is too small to call. It is worth testing again at
   3B/7B, where the absolute rates are higher.

### Follow-ups proposed (both applied in September 2026)

- **Math recipe.** Raise the gsm8k `eval_max_new_tokens` from 256 to 1024. This
  matches the budget of math500 and costs no wall-clock time at the observed
  cap rates.
- **gsm8k eval matcher.** Adopt boxed-first extraction, so that cross-domain
  evals score answers in the Math format. Like the comma fix, this change only
  loosens the matcher. The training rewards stay untouched. Only the eval
  `is_correct` that the env owns changes.

## How to reproduce

Each entry names the tools for one stage of the benchmark.

- **Recipes.** `experiments/gsm8k_1.5b.yaml` and `experiments/math_1.5b.yaml`
  hold the settings of all five algorithms, one row for each.
- **Runs.** `tools/run_2x4090_gsm8k_3seed.sh` runs gsm8k v1, and
  `tools/run_2x4090_math_3seed.sh` runs Math without GRPO. Each runs 3 seeds ×
  the algorithms of these recipes. First set `REPO` at
  the top of each script to the folder of your own clone.
- **Aggregation.** `tools/aggregate_seeds.py` produces the mean ± std tables.
- **Plots.** `tools/plot_benchmark.py`, `tools/plot_topp_ab.py` and
  `tools/plot_wallclock.py` draw the figures.
- **Offline re-scoring.** `tools/rescore_evals.py` scores saved eval dumps
  again through a fixed verifier. `vivace-eval` evaluates saved adapters again,
  for example with a different token budget.

## Pending

Two items were open when this record was written.

- **Cluster.** The headline runs at 3B/7B on a cluster are still to do.
- **GSPO clip band.** The bf16-noise premise for an fp32-epsilon re-test was
  refuted. A 0.5B sweep of eps over 2e-3…0.2 gave 40-45%, flat within seed
  noise. The 3-seed check of 1e-2 against 0.2 has not been run, so the GSPO
  rows use clip 0.2.
