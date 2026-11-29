# CuriosityWM: Online Exploratory World Models via Curiosity-Driven Data Collection

<p align="center"><em>Deep Decision Making and Reinforcement Learning — Final Project (NYU)</em></p>
<p align="center"><a href="https://rivu-nyu.github.io/curiosity-wm/">Project Page</a> · <a href="#how-to-run">How to Run</a> · <a href="#repository-structure">Code</a></p>

<table align="center">
  <tr>
    <td align="center"><strong>Rivujit Das</strong><br>rd3681@nyu.edu</td>
    <td align="center"><strong>Jayesh Chaudhari</strong><br>jsc9903@nyu.edu</td>
    <td align="center"><strong>Satyam Kumar</strong><br>sk12075@nyu.edu</td>
    <td align="center"><strong>Varad Vijay Suryavanshi</strong><br>vs3273@nyu.edu</td>
  </tr>
</table>

> **Effective world models may require not simply more experience, but better experience — particularly experience that captures the interactions and dynamics that matter for downstream decision-making.**

CuriosityWM investigates how **curiosity-driven online experience collection** influences the quality, sample efficiency and downstream planning capabilities of latent world models.

> [!IMPORTANT]
> **How to read the numbers in this README.** Every value is labelled with its status, and the figures encode it visually:
>
> | Status | In figures | Meaning |
> |---|---|---|
> | **Published** | solid blue | Reported in prior work (external baseline / reference). |
> | **Preliminary estimate** | solid orange, `~` prefix | Approximate qualitative estimate from our early runs. |
> | **Projected** | hatched green | A planning target or hypothesis. **Not a measurement.** |
>
> Projected values and sensitivity ranges are planning estimates, not measured results or statistical confidence intervals. They will be replaced with measurements as runs complete.

## Contents
- [Research Objective](#research-objective)
- [Method Overview](#method-overview)
- [Findings](#findings)
  1. [Greedy exploration produces limited and repetitive experience](#finding-1-greedy-exploration-produces-limited-and-repetitive-experience)
  2. [Structured curiosity-driven exploration could improve world-model planning](#finding-2-structured-curiosity-driven-exploration-could-improve-world-model-planning)
  3. [Iterative training and planning may reduce the data-distribution gap](#finding-3-iterative-training-and-planning-may-reduce-the-data-distribution-gap)
  4. [Task-specific curiosity may be more effective than generic novelty](#finding-4-task-specific-curiosity-may-be-more-effective-than-generic-novelty)
  5. [Mixed exploration could improve DreamerV3 performance](#finding-5-mixed-exploration-could-improve-dreamerv3-performance)
  6. [Exploratory data may affect world-model learning and policy optimization differently](#finding-6-exploratory-data-may-affect-world-model-learning-and-policy-optimization-differently)
  7. [Exploration may exhibit an inverted-U relationship with performance](#finding-7-exploration-may-exhibit-an-inverted-u-relationship-with-performance)
  8. [Task-relevant interaction coverage may matter more than dataset size alone](#finding-8-task-relevant-interaction-coverage-may-matter-more-than-dataset-size-alone)
- [Overall Research Conclusion](#overall-research-conclusion)
- [Experimental Reporting Protocol](#experimental-reporting-protocol)
- [Implementation Status](#implementation-status)
- [Reproducing the Findings](#reproducing-the-findings)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [References](#references)

## Research Objective

Our research investigates whether world models can acquire useful knowledge about environment dynamics through **targeted online exploration**, without relying on large, pre-collected expert demonstration datasets.

We study this question in two complementary environments:

- **PushT** — a DINOv2-based latent world model (DINO-WM style) used for goal-conditioned planning.
- **Atari Breakout** — DreamerV3 with mixed exploration and selective imagination masking.

**Central hypothesis.** The usefulness of collected experience depends not only on its *quantity* but on whether it captures interactions that are relevant to the environment's underlying dynamics.

## Method Overview

| Component | Idea |
|---|---|
| **Method 1 — Online exploratory WM** | An action scorer picks the reward-maximising (optimal) action and the best *exploratory* action under an intrinsic reward; short exploratory branches are collected around the optimal path and both are used to train the world model. |
| **Tree-based local search** | Within a local window around the optimal path, alternative branches are rolled out; a better branch replaces the current optimal path, and all branches become suboptimal training data. |
| **Method 2 — Iterative training and planning** | Alternate world-model training, CEM-MPC planning, and environment interaction, feeding planned trajectories back into training. |
| **Mixed exploration (DreamerV3)** | Of 32 parallel environments, 16 follow the policy, 4 act randomly and 12 follow region-based pixel-change exploration. |
| **Selective imagination masking** | Keep exploratory experience for world-model learning while separating it from selected actor-training computations. |

<p align="center">
  <img src="docs/images/arrow1.png" width="760" alt="Optimal and suboptimal paths"/><br>
  <sub><strong>Figure 1.</strong> Blue: optimal path (according to the action scorer); red: suboptimal exploratory paths.</sub>
</p>

<p align="center">
  <img src="docs/images/as.png" width="420" alt="Action scorer"/>
  &nbsp;&nbsp;
  <img src="docs/images/arrow2.png" width="420" alt="Tree based local search"/><br>
  <sub><strong>Figure 2.</strong> Action scorer (left) and tree-based local search (right).</sub>
</p>

<p align="center">
  <img src="docs/images/EA.png" width="420" alt="Existing architecture"/>
  &nbsp;&nbsp;
  <img src="docs/images/PA.png" width="420" alt="Proposed architecture"/><br>
  <sub><strong>Figure 3.</strong> Existing DINO-WM pipeline (left) vs our iterative training-and-planning loop (right).</sub>
</p>

## Findings

### Finding 1: Greedy exploration produces limited and repetitive experience

In preliminary experiments with Method 1, greedy action selection produced repetitive and insufficiently diverse trajectories. The agent struggled to collect experiences involving meaningful physical interactions with the T-shaped object, which limited the world model's exposure to important object dynamics and reduced its downstream planning capabilities.

| Environment | Configuration | Result | Status |
|---|---|---:|---|
| PushT | Method 1, greedy action scorer | ~15% success | Preliminary estimate |
| Breakout | DINO-WM with reward head | ~4 return | Preliminary estimate |

<p align="center">
  <img src="docs/gifs/output_final_0_failure-ezgif.com-video-to-gif-converter.gif" width="260" alt="PushT greedy rollout"/>
  &nbsp;&nbsp;
  <img src="docs/gifs/episode1-ezgif.com-video-to-gif-converter.gif" width="260" alt="Breakout DINO-WM rollout"/><br>
  <sub>Qualitative rollouts from early runs: PushT with the greedy scorer (left) and Breakout with DINO-WM (right).</sub>
</p>

These observations motivated us to move beyond purely greedy action selection toward more structured exploration strategies.

### Finding 2: Structured curiosity-driven exploration could improve world-model planning

We introduce tree-search-based action exploration combined with a **collision-based intrinsic reward**. Rather than rewarding arbitrary environmental novelty, this encourages the agent to collect transitions involving meaningful physical interactions.

<p align="center"><img src="docs/figures/pusht_success.svg" width="860" alt="PushT planning success rate by method"/></p>

| Method | Success rate | Status |
|---|---:|---|
| DINO-WM with offline expert data | 90% | Published |
| DINO-WM with offline random data | 35% | Projected |
| Method 1 — greedy action scorer | ~15% | Preliminary estimate |
| Method 1 + tree search + collision reward | 55% | Projected |
| Method 2 — iterative training and planning | 68% | Projected |
| Method 2 + neural action scorer | 78% (range 73–83%) | Projected |

The full method **targets** approximately 78% planning success (sensitivity range 73–83%). At the central projection this would be about **87% of expert-trained DINO-WM performance** (78 / 90) without any pre-collected offline training trajectories — which, if achieved, would demonstrate the potential of targeted online data collection to reduce dependence on expert datasets.

> **Code:** [`tree_search.py`](oewm/exploration/tree_search.py) · [`rewards.py`](oewm/exploration/rewards.py) (`collisions`) · [`neural_scorer.py`](oewm/exploration/neural_scorer.py) · experiment [`experiments/pusht_methods.yaml`](experiments/pusht_methods.yaml)

### Finding 3: Iterative training and planning may reduce the data-distribution gap

Method 2 introduces a feedback loop between world-model learning, planning and environment interaction: the world model is trained on collected experience, used to plan subsequent interactions, and then updated with the newly collected trajectories. This gives the model the opportunity to progressively improve its understanding of the states encountered during planning.

| Step | Projected success | Change |
|---|---:|---:|
| Method 1 + tree search + collision reward | 55% | — |
| Method 2 — iterative training and planning | 68% | +13 pts |
| Method 2 + neural action scorer | 78% | +10 pts |

*Hypothesis:* learned action scoring and iterative data collection improve the relevance and diversity of the training distribution.

### Finding 4: Task-specific curiosity may be more effective than generic novelty

We compare intrinsic reward mechanisms under the Method 2 architecture.

<p align="center"><img src="docs/figures/intrinsic_rewards.svg" width="860" alt="Projected success and contact coverage by intrinsic reward"/></p>

| Intrinsic reward | Projected success | Projected contact coverage |
|---|---:|---:|
| No intrinsic reward | 40% | 8% |
| Whole-frame pixel change | 52% | 15% |
| Random Network Distillation | 58% | 19% |
| Pusher–T collision reward | 68% | 34% |

The collision reward directly encourages pusher–object interactions. Compared with whole-frame pixel change, it targets transitions that may carry more information about object displacement, rotation and contact-dependent dynamics.

*Hypothesis:* task-relevant curiosity provides a more effective learning signal than generic visual novelty in manipulation environments.

> **Code:** [`rewards.py`](oewm/exploration/rewards.py) (`none`, `pixel_change`, `collisions`) · [`rnd.py`](oewm/exploration/rnd.py) · [`coverage.py`](oewm/analysis/coverage.py) · experiment [`experiments/pusht_intrinsic.yaml`](experiments/pusht_intrinsic.yaml)

### Finding 5: Mixed exploration could improve DreamerV3 performance

For Atari Breakout we use a mixed exploration architecture over **32 parallel environments**:

| Environments | Count | Behaviour |
|---|---:|---|
| 0–15 | 16 | Learned policy (unchanged DreamerV3) |
| 16–19 | 4 | Uniform random actions |
| 20–31 | 12 | Region-based pixel-change exploration (bricks, ball/paddle, score) |

This allocates 50% of workers to policy-guided experience and 50% to alternative exploration. Region-based pixel-change rewards encourage interactions with meaningful visual changes such as brick destruction and ball or paddle movement.

<p align="center"><img src="docs/figures/breakout_return.svg" width="860" alt="Breakout episode return by method"/></p>

| Method | Episode return | Status |
|---|---:|---|
| Random policy | 1.7 | Published (Atari 100k) |
| Human reference | 30.5 | Published (Atari 100k) |
| DreamerV3, published | ~31.1 | Published — external reference, subject to matching evaluation protocols |
| DINO-WM Method 1 | ~4 | Preliminary estimate |
| Vanilla DreamerV3 (our reproduction) | 22 | Projected |
| DreamerV3 + mixed exploration | 30 | Projected |
| DreamerV3 + mixed exploration + imagination masking | 36 | Projected |

The full method **targets** an average episode return of about 36 within an aggregate budget of 100,000 agent steps. If achieved, this would be roughly a **64% improvement over our projected vanilla DreamerV3 reproduction** (36 / 22) and about **18% above the human reference** (36 / 30.5).

Our objective is to improve our *controlled* DreamerV3 reproduction through targeted exploration — **not** to claim state-of-the-art Atari performance.

<p align="center">
  <img src="docs/gifs/episode1_gray-ezgif.com-video-to-gif-converter.gif" width="260" alt="DreamerV3 mixed exploration rollout"/><br>
  <sub>Qualitative rollout from an early, short DreamerV3 mixed-exploration run.</sub>
</p>

### Finding 6: Exploratory data may affect world-model learning and policy optimization differently

Exploratory trajectories provide diverse information about environment dynamics, including states the current policy rarely encounters. However, the usefulness of this experience for **world-model learning** does not automatically imply that every exploratory action should contribute equally to **actor optimization**.

We introduce **selective imagination masking** to investigate whether separating exploratory experience from selected actor-training computations can improve policy learning while retaining the benefits of diverse world-model training data.

| Configuration | Projected Breakout return |
|---|---:|
| Mixed exploration, no masking | 30 |
| Mixed exploration + selective masking | 36 (+20%) |

**Mechanism.** Every environment is tagged with an `is_explore` flag that is stored in the replay buffer. The world-model loss uses all replayed data unchanged. In the actor-critic update, imagined rollouts that start from exploratory states get zero weight in the actor loss (mode `actor`), or in both the actor and critic losses (mode `actor_critic`). The remaining weights are renormalised so the effective learning rate is unchanged.

> **Code:** [`dreamerv3_explore/masking.py`](dreamerv3_explore/masking.py) (DreamerV3 integration in [`dreamerv3_explore/README.md`](dreamerv3_explore/README.md#3-selective-imagination-masking-finding-6))

> [!NOTE]
> The effect of masking has not been measured yet; the values above are projections.

### Finding 7: Exploration may exhibit an inverted-U relationship with performance

We vary the proportion of exploratory environments.

<p align="center"><img src="docs/figures/exploration_fraction.svg" width="860" alt="Projected Breakout return by exploration fraction"/></p>

| Exploration fraction | Without masking | With masking |
|---:|---:|---:|
| 0% | 22 | 22 |
| 25% | 28 | 31 |
| 50% | 30 | 36 |
| 75% | 19 | 29 |

*All values projected.* These targets suggest that moderate exploration (about 50% among the tested settings) may balance experience diversity and policy-directed learning better than too little or too much exploration. We also hypothesize that selective masking becomes **more valuable as the exploratory fraction grows** (projected gap: +3 at 25%, +6 at 50%, +10 at 75%).

Effective exploration is not simply about maximizing novelty, but about balancing experience diversity with downstream policy learning.

> **Code:** `assign_modes(explore_fraction=…)` in [`mixed_batch.py`](dreamerv3_explore/mixed_batch.py) · sweep [`sweep_breakout.sh`](dreamerv3_explore/sweep_breakout.sh)

### Finding 8: Task-relevant interaction coverage may matter more than dataset size alone

**This is the central research hypothesis of CuriosityWM.**

In physical manipulation environments such as PushT, interactions involving object contact provide information about dynamics that may be under-represented in free-motion trajectories. A large dataset of predominantly non-interactive experience may therefore be *less* useful for learning contact-dependent dynamics than a smaller, targeted dataset.

We hypothesize that the **proportion and diversity of meaningful physical interactions** in the training data may be a stronger predictor of downstream planning performance than the total number of collected transitions. We propose three complementary analyses to test this:

**1. Contact coverage vs dataset size.** Measure planning success, contact-state coverage and total transition count across methods, dataset sizes and seeds; use controlled comparisons and regression to test whether contact coverage stays predictive after accounting for dataset size and collection method.

| Exploratory correlation target | Pearson r (proposed, not measured) |
|---|---:|
| Contact coverage vs planning success | ≈ 0.85 |
| Dataset size vs planning success | ≈ 0.30 |

**2. Contact-dependent prediction error.** Compare latent prediction error on contact transitions against free-motion transitions. Target: a contact-to-free-motion error ratio of about **3.0 for random-data training, decreasing toward 1.5 with collision-based exploration** — evidence that interaction-aware collection improves modelling of physically important transitions.

**3. Controlled dataset comparisons.** Build offline training subsets that vary size and contact coverage independently (equal size / different coverage, and similar coverage / different size). Test whether datasets with comparable interaction coverage reach similar planning success, using an exploratory equivalence margin of **5 percentage points**. Also examine the diversity of contact locations, angles, object orientations and resulting object motion, rather than treating all contacts as equally informative.

> **Code:** [`analysis/coverage.py`](oewm/analysis/coverage.py) (coverage + contact diversity) · [`analysis/prediction_error.py`](oewm/analysis/prediction_error.py) (contact vs free error) · [`analysis/subsets.py`](oewm/analysis/subsets.py) + [`scripts/coverage_study.py`](scripts/coverage_study.py) (controlled subsets) · [`analysis/stats.py`](oewm/analysis/stats.py) (Pearson, OLS, TOST equivalence)

## Overall Research Conclusion

Our preliminary observations indicate that greedy exploration can produce insufficiently diverse training experience for latent world models.

The proposed CuriosityWM architecture addresses this through structured curiosity-driven exploration, interaction-specific intrinsic rewards, iterative world-model training, learned action scoring and selective imagination masking.

The projected results suggest that targeted online experience collection *could* approach expert-trained world-model planning performance without pre-collected expert datasets, and that in RL environments mixed exploration combined with selective masking *may* improve the balance between world-model learning and policy optimization.

The broader contribution is the hypothesis that world-model learning should prioritize the **relevance, diversity and dynamical information content** of collected experience, rather than focusing exclusively on the volume of training data.

## Experimental Reporting Protocol

- **PushT:** success over **50 evaluation episodes per seed**, with the same DINOv2 encoder, CEM-MPC planner configuration, planning horizon and evaluation protocol for every method.
- **Breakout:** the **100,000 agent-step budget is counted across all parallel environments**; consistent evaluation settings for all internally reproduced methods.
- **Seeds:** mean ± standard deviation over **at least three independent seeds**.
- **Also reported:** total collected transitions, wall-clock training time, contact coverage and latent prediction error where applicable.
- Projected values and sensitivity ranges are planning estimates, not measured results or confidence intervals, and will be replaced with measurements as runs complete. We make no claims of statistical significance, state-of-the-art performance or proven sample-efficiency improvements.

Figures are generated from the values in [`docs/figures/make_figures.py`](docs/figures/make_figures.py). To update a result, edit its value and set its status to `"measured"`, then run `python docs/figures/make_figures.py`.

## Implementation Status

All components needed for the findings are implemented. **No experiments have been run with this code yet.** Every number above is a published baseline, a preliminary estimate or a projection.

| Component | Finding | Location |
|---|---|---|
| PushT / Atari / ToyPush envs with state snapshot & restore | all | [`oewm/envs/`](oewm/envs/) |
| Action scorer (optimal + exploratory action) | 1, 2 | [`oewm/exploration/action_scorer.py`](oewm/exploration/action_scorer.py) |
| Tree-based local search | 2 | [`oewm/exploration/tree_search.py`](oewm/exploration/tree_search.py) |
| Neural action scorer (distilled from logged lookahead scores, top-k verified) | 2, 3 | [`oewm/exploration/neural_scorer.py`](oewm/exploration/neural_scorer.py), [`scripts/train_scorer.py`](scripts/train_scorer.py) |
| Intrinsic rewards: none, whole-frame / region pixel change, collisions | 4 | [`oewm/exploration/rewards.py`](oewm/exploration/rewards.py) |
| Random Network Distillation | 4 | [`oewm/exploration/rnd.py`](oewm/exploration/rnd.py) |
| DINOv2 + ViT latent world model, CEM-MPC planner | all | [`oewm/models/`](oewm/models/), [`oewm/planning/cem.py`](oewm/planning/cem.py) |
| Method 2 iterative training + planning (optional neural scorer) | 3 | [`scripts/iterative_train.py`](scripts/iterative_train.py) |
| DreamerV3 32-env mixed exploration, configurable exploration fraction | 5, 7 | [`dreamerv3_explore/`](dreamerv3_explore/) |
| Selective imagination masking | 6 | [`dreamerv3_explore/masking.py`](dreamerv3_explore/masking.py) |
| Contact coverage and contact diversity | 4, 8 | [`oewm/analysis/coverage.py`](oewm/analysis/coverage.py) |
| Contact vs free-motion prediction error | 8 | [`oewm/analysis/prediction_error.py`](oewm/analysis/prediction_error.py) |
| Controlled size × coverage subsets | 8 | [`oewm/analysis/subsets.py`](oewm/analysis/subsets.py), [`scripts/coverage_study.py`](scripts/coverage_study.py) |
| Multi-seed experiment runner, mean ± std, Pearson / OLS / TOST | protocol | [`oewm/experiment.py`](oewm/experiment.py), [`scripts/run_experiments.py`](scripts/run_experiments.py), [`scripts/analyze_results.py`](scripts/analyze_results.py) |

The DreamerV3 components plug into the official DreamerV3 code through small patches (see [`dreamerv3_explore/README.md`](dreamerv3_explore/README.md)). Attribute names may need adapting to the DreamerV3 version you check out.

## Reproducing the Findings

| Finding | Command | Output |
|---|---|---|
| 2, 3 — method comparison | `python scripts/run_experiments.py experiments/pusht_methods.yaml` | `runs/experiments/pusht_methods/results.csv` |
| 4 — intrinsic rewards | `python scripts/run_experiments.py experiments/pusht_intrinsic.yaml` | `runs/experiments/pusht_intrinsic/results.csv` |
| 5, 6, 7 — Breakout | `bash dreamerv3_explore/sweep_breakout.sh` then `python -m dreamerv3_explore.collect_scores runs/dreamer` | `runs/dreamer/results.csv` |
| 8 — controlled subsets | `python scripts/coverage_study.py experiments/pusht_coverage.yaml` (after 2–4) | `runs/experiments/pusht_coverage/results.csv` |
| 8 — statistics | `python scripts/analyze_results.py runs/experiments/*/results.csv --finding8` | `report.md`, `summary.csv`, `finding8.json` |

Each results row records success rate, return, total transitions, contact coverage, contact diversity, contact/free prediction error, and training and evaluation wall-clock time for one (variant, seed). `analyze_results.py` aggregates mean ± std over seeds and writes a Markdown report. Interrupted sweeps resume automatically: runs that already have a results row are skipped.

## Repository Structure

```
.
├── configs/
│   ├── pusht.yaml               # PushT: DINOv2 ViT-S/14 encoder, goal-image CEM planning
│   ├── atari_breakout.yaml      # Breakout: region pixel-change exploration, reward-head planning
│   └── debug.yaml               # ToyPush env + small CNN encoder: end-to-end check on CPU
├── experiments/                 # variant x seed definitions for Findings 2-4 and 8
├── oewm/                        # CuriosityWM Python package
│   ├── envs/                    # PushT, Atari and ToyPush wrappers with snapshot/restore
│   ├── exploration/
│   │   ├── action_scorer.py     # lookahead action scorer (optimal + exploratory)
│   │   ├── tree_search.py       # tree-based local search; trajectories with contacts/states
│   │   ├── rewards.py           # optimal and intrinsic rewards (none, pixel change, collisions)
│   │   ├── rnd.py               # Random Network Distillation
│   │   ├── neural_scorer.py     # learned action scorer
│   │   └── score_log.py         # logged lookahead scores (training data for the scorer)
│   ├── data/                    # online collector (Method 1) + trajectory dataset
│   ├── models/                  # DINOv2 encoder, frame-causal ViT predictor, world model
│   ├── planning/cem.py          # CEM planner in latent space + MPC loop
│   ├── analysis/                # coverage, contact prediction error, subsets, statistics
│   ├── experiment.py            # multi-seed experiment orchestration
│   └── trainer.py               # training loop, checkpoints, CSV logs
├── scripts/
│   ├── collect_data.py          # Method 1: exploratory data collection
│   ├── train_wm.py              # train the world model
│   ├── train_scorer.py          # train the neural action scorer
│   ├── plan.py                  # CEM-MPC evaluation (50 episodes per seed)
│   ├── iterative_train.py       # Method 2: alternate training and planning
│   ├── run_experiments.py       # run an experiments/*.yaml sweep
│   ├── coverage_study.py        # Finding 8 controlled subsets
│   ├── analyze_dataset.py       # coverage / prediction error of a dataset
│   └── analyze_results.py       # mean ± std, Pearson, OLS, equivalence tests
├── dreamerv3_explore/           # DreamerV3: mixed exploration, masking, sweep, log parsing
├── docs/
│   ├── figures/                 # result figures (SVG) + make_figures.py
│   ├── images/, gifs/, videos/  # method diagrams and qualitative rollouts
│   └── index.md                 # project page (GitHub Pages)
├── requirements.txt
└── pyproject.toml
```

## How to Run

### Installation

```bash
git clone https://github.com/rivu-nyu/curiosity-wm.git
cd curiosity-wm

python -m venv .venv && source .venv/bin/activate     # or: conda create -n curiositywm python=3.10
pip install -r requirements.txt
pip install -e .
```

- A CUDA GPU is strongly recommended for training with the DINOv2 encoder.
- DINOv2 weights are downloaded automatically by `torch.hub` on first use.
- Atari ROMs ship with `ale-py >= 0.9`; PushT comes from `gym-pusht`.
- **No dataset download is needed** — all training data is collected online.

### Quick sanity check (CPU)

Uses the pure-numpy ToyPush environment and a small CNN encoder, so no simulator or weight downloads are needed:

```bash
python scripts/collect_data.py    --config configs/debug.yaml --log-scores
python scripts/train_wm.py        --config configs/debug.yaml
python scripts/plan.py            --config configs/debug.yaml --ckpt runs/debug/checkpoints/best.pt
python scripts/iterative_train.py --config configs/debug.yaml run_dir=runs/debug_m2   # Method 2 + neural scorer
python scripts/analyze_dataset.py --data runs/debug/data/explore --ckpt runs/debug/checkpoints/best.pt
```

### Method 1 — Online exploratory world model

```bash
# PushT
python scripts/collect_data.py --config configs/pusht.yaml          # -> runs/pusht/data/explore/*.npz
python scripts/train_wm.py     --config configs/pusht.yaml          # -> runs/pusht/checkpoints/{best,last}.pt
python scripts/plan.py         --config configs/pusht.yaml --ckpt runs/pusht/checkpoints/best.pt

# Atari Breakout
python scripts/collect_data.py --config configs/atari_breakout.yaml
python scripts/train_wm.py     --config configs/atari_breakout.yaml
python scripts/plan.py         --config configs/atari_breakout.yaml --ckpt runs/breakout/checkpoints/best.pt
```

Pick the intrinsic reward with `collect.explore_reward=…`: `none`, `pixel_change`, `rnd`, `collisions`, `collisions_plus_motion` (PushT) or `pixel_change_{upper,middle,lower,full}` (Atari). Use `collect.mode=random` for the random-data baseline.

### Method 2 — Iterative training and planning

```bash
python scripts/iterative_train.py --config configs/pusht.yaml
python scripts/iterative_train.py --config configs/pusht.yaml --skip-collect   # reuse Method 1 data
```

Per-iteration returns and losses are written to `runs/pusht/iterative_history.json`.

**Neural action scorer.** With `iterative.neural_scorer=true`, the lookahead scores from data collection are logged and the scorer is retrained after every iteration. It is then used for that iteration's exploration. To train and use it on its own:

```bash
python scripts/collect_data.py --config configs/pusht.yaml --log-scores        # -> runs/pusht/scorer_logs/
python scripts/train_scorer.py --config configs/pusht.yaml                     # -> checkpoints/scorer/scorer.pt
python scripts/collect_data.py --config configs/pusht.yaml collect.scorer=neural \
    collect.scorer_ckpt=runs/pusht/checkpoints/scorer/scorer.pt
```

### Mixed exploration in DreamerV3

```bash
# stand-alone demo of the 32-env mixed batch (no DreamerV3 needed)
python -m dreamerv3_explore.demo_mixed_batch --envs 32 --steps 500 --gif-dir runs/dreamer_demo

# full training: clone + patch the official DreamerV3 (see dreamerv3_explore/README.md), then
DREAMER_DIR=external/dreamerv3 STEPS=1e5 EXPLORE_FRACTION=0.5 MASK=actor SEED=0 \
  bash dreamerv3_explore/run_breakout.sh
```

### Config overrides and outputs

Every script accepts `key.subkey=value` overrides, e.g. `train.epochs=20 model.encoder=cnn plan.horizon=8`.

| Path | Content |
|---|---|
| `runs/<env>/data/explore/*_opt.npz`, `*_subNNN.npz` | optimal and exploratory trajectories |
| `runs/<env>/checkpoints/{best,last}.pt`, `train_log.csv` | world-model checkpoints and losses |
| `runs/<env>/eval/*.gif`, `results.json` | planning rollouts, success rate, returns |
| `runs/<env>/scorer_logs/`, `checkpoints/scorer/` | neural action scorer training data and checkpoints |
| `runs/experiments/<name>/results.csv`, `report.md` | one row per (variant, seed); aggregated report |

## References

- G. Zhou, H. Pan, Y. LeCun, L. Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, 2024.
- D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap. *Mastering Diverse Domains through World Models* (DreamerV3), 2023.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- Y. Burda, H. Edwards, A. Storkey, O. Klimov. *Exploration by Random Network Distillation*, 2018.
- L. Kaiser et al. *Model-Based Reinforcement Learning for Atari* (Atari 100k benchmark), 2019.
