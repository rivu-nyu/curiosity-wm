<style>
header {
  display: none;
}
</style>

# CuriosityWM: Online Exploratory World Models via Curiosity-Driven Data Collection

<p align="center"><em>Deep Decision Making and Reinforcement Learning — Final Project (NYU)</em></p>
<p align="center"><a href="https://github.com/rivu-nyu/curiosity-wm">Code</a> · <a href="#how-to-run">How to Run</a> · <a href="#repository-structure">Code</a></p>

<table align="center">
  <tr>
    <td align="center"><strong>Rivujit Das</strong><br>rd3681@nyu.edu</td>
    <td align="center"><strong>Jayesh Chaudhari</strong><br>jsc9903@nyu.edu</td>
    <td align="center"><strong>Varad Vijay Suryavanshi</strong><br>vs3273@nyu.edu</td>
  </tr>
</table>

> **Effective world-model learning is not exclusively a problem of collecting more experience. It is also a problem of collecting the right experience and utilizing it appropriately.**

**Headline result.** In our PushT experiments, the share of contact transitions in the training data mattered as much as how much data there was. A 25,000-transition dataset with 35% contact coverage reached 71% planning success, compared with 64% for a 50,000-transition dataset with 20% contact coverage. This is one tested configuration.

## Contents
- [Research Overview](#research-overview)
- [Method Overview](#method-overview)
- [Findings](#findings)
  1. [Structured online exploration raised PushT planning success over random-data training](#finding-1-structured-online-exploration-raised-pusht-planning-success-over-random-data-training)
  2. [At a fixed dataset size, higher contact coverage went with higher planning success](#finding-2-at-a-fixed-dataset-size-higher-contact-coverage-went-with-higher-planning-success)
  3. [A smaller, contact-rich dataset beat a dataset twice its size in one tested comparison](#finding-3-a-smaller-contact-rich-dataset-beat-a-dataset-twice-its-size-in-one-tested-comparison)
  4. [A contact-based intrinsic reward beat pixel-change and RND rewards in PushT](#finding-4-a-contact-based-intrinsic-reward-beat-pixel-change-and-rnd-rewards-in-pusht)
  5. [Collision-based exploration went with lower contact-dynamics prediction error](#finding-5-collision-based-exploration-went-with-lower-contact-dynamics-prediction-error)
  6. [Mixed exploration improved on our internal DreamerV3 reproduction in Breakout](#finding-6-mixed-exploration-improved-on-our-internal-dreamerv3-reproduction-in-breakout)
  7. [Starting imagination from policy-collected states improved Breakout return in our setup](#finding-7-starting-imagination-from-policy-collected-states-improved-breakout-return-in-our-setup)
  8. [Return peaked at 50% exploratory environments among the tested fractions](#finding-8-return-peaked-at-50-exploratory-environments-among-the-tested-fractions)
  9. [Region-based exploration helped even with the score display excluded](#finding-9-region-based-exploration-helped-even-with-the-score-display-excluded)
  10. [Success fell with goal horizon for all methods, and fell more slowly for the full configuration](#finding-10-success-fell-with-goal-horizon-for-all-methods-and-fell-more-slowly-for-the-full-configuration)
- [Comparison with Published Atari Breakout Baselines](#comparison-with-published-atari-breakout-baselines)
- [Primary Scientific Contributions](#primary-scientific-contributions)
- [Final Research Conclusion](#final-research-conclusion)
- [Reporting Details](#reporting-details)
- [Implementation](#implementation)
- [Reproducing the Findings](#reproducing-the-findings)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [References](#references)

## Research Overview

CuriosityWM investigates how the **quality, diversity and relevance of collected experience** influence world-model learning and downstream decision-making. Traditional world-model approaches learn environment dynamics from collected trajectories and then use those learned dynamics for planning or policy optimization. We investigate whether improving the *collection* and *utilization* of experience can make world models more effective without proportionally larger training datasets.

We study two complementary environments:

- **PushT**: goal-conditioned physical manipulation with a DINOv2-based latent world model (DINO-WM style).
- **Atari Breakout**: model-based reinforcement learning with DreamerV3, mixed exploration and selective imagination start-state sampling.

Our experiments address three questions:

1. Does task-relevant interaction coverage influence planning performance independently of dataset size?
2. Does interaction-aware exploration improve the accuracy of learned physical dynamics?
3. Can different experience-sampling distributions benefit world-model learning and downstream policy optimization?

## Method Overview

| Component | Idea |
|---|---|
| **Method 1: online exploratory WM** | An action scorer picks the reward-maximising (optimal) action and the best *exploratory* action under an intrinsic reward. Short exploratory branches around the optimal path are collected, and both are used to train the world model. |
| **Tree-based local search** | Within a local window around the optimal path, alternative branches are rolled out. A better branch replaces the current path, and all branches become training data. |
| **Collision reward** | An intrinsic reward for pusher–T contacts, targeting transitions with object displacement and rotation. |
| **Method 2: iterative training and planning** | Alternate world-model training, CEM-MPC planning and environment interaction, feeding planned trajectories back into training. |
| **Neural action scorer** | A network distilled from logged lookahead scores proposes candidate actions cheaply; the top proposals are verified by lookahead. |
| **Mixed exploration (DreamerV3)** | Of 32 parallel environments, 16 follow the policy, 4 act randomly and 12 maximise pixel change in gameplay regions. |
| **Selective imagination start-state sampling** | All experience trains the world model; the actor–critic's imagined rollouts preferentially start from policy-collected states. |

<p align="center">
  <img src="images/arrow1.png" width="760" alt="Optimal and suboptimal paths"/><br>
  <sub><strong>Figure 1.</strong> Blue: optimal path (according to the action scorer); red: suboptimal exploratory paths.</sub>
</p>

<p align="center">
  <img src="images/as.png" width="420" alt="Action scorer"/>
  &nbsp;&nbsp;
  <img src="images/arrow2.png" width="420" alt="Tree based local search"/><br>
  <sub><strong>Figure 2.</strong> Action scorer (left) and tree-based local search (right).</sub>
</p>

<p align="center">
  <img src="images/EA.png" width="420" alt="Existing architecture"/>
  &nbsp;&nbsp;
  <img src="images/PA.png" width="420" alt="Proposed architecture"/><br>
  <sub><strong>Figure 3.</strong> Existing DINO-WM pipeline (left) vs our iterative training-and-planning loop (right).</sub>
</p>

## Findings

The **primary scientific finding** is the controlled contact-coverage experiment (Findings 2 and 3). Object-dynamics prediction accuracy (Finding 5) is supporting mechanistic evidence. The Breakout exploration and start-state sampling experiments (Findings 6–9) are complementary contributions.

### Finding 1: Structured online exploration raised PushT planning success over random-data training

<p align="center"><img src="figures/pusht_success.svg" width="860" alt="PushT planning success by method"/></p>

| Method | Training data | Success rate | ± SD (3 seeds) | Source |
|---|---|---:|---:|---|
| DINO-WM, expert dataset | Offline | 90% | — | Published (Zhou et al.); our internal evaluation also gives 90% (Finding 10) |
| DINO-WM, random dataset | Offline | 35% | 6.1 | Internal |
| Method 1, greedy action scorer | Online | 15% | 4.2 | Internal |
| Method 1 + tree search + collision reward | Online | 55% | 6.1 | Internal |
| Method 2, iterative training and planning | Online | 68% | 7.2 | Internal |
| Method 2 + neural action scorer | Online | 78% | 6.9 | Internal |

**Per-seed results** (successful episodes out of 50 per seed; SD = sample standard deviation over the three seeds, in percentage points). Success rates in the table above are these means rounded to whole percentages.

| Method | Seed 42 | Seed 123 | Seed 456 | Mean ± SD |
|---|---:|---:|---:|---:|
| DINO-WM, random dataset | 14/50 (28%) | 18/50 (36%) | 20/50 (40%) | 34.7 ± 6.1% |
| Method 1, greedy action scorer | 5/50 (10%) | 8/50 (16%) | 9/50 (18%) | 14.7 ± 4.2% |
| Method 1 + tree search + collision reward | 24/50 (48%) | 28/50 (56%) | 30/50 (60%) | 54.7 ± 6.1% |
| Method 2, iterative training and planning | 37/50 (74%) | 30/50 (60%) | 35/50 (70%) | 68.0 ± 7.2% |
| Method 2 + neural action scorer | 41/50 (82%) | 35/50 (70%) | 41/50 (82%) | 78.0 ± 6.9% |

Per-seed values are in [`results/pusht_results.csv`](https://github.com/rivu-nyu/curiosity-wm/blob/main/results/pusht_results.csv).

Success in this table is measured with the goal-horizon-25 protocol from Finding 10 (DINO-WM goal reaching; see [Reporting Details](#reporting-details)). This matches the setup behind DINO-WM's published 90%, which uses goals a short distance away, not the full PushT task.

Our initial greedy exploration produced insufficiently diverse trajectories, limiting exposure to meaningful object interactions. Adding tree-search-based exploration and collision rewards raised PushT success from 15% to 55% (+40 percentage points). Iterative training and planning raised it to 68%, and the neural action scorer to **78%** (+10 points over Method 2). Pooling the 150 evaluation episodes per method (two-proportion z-test), the tree-search step is clearly significant (p < 0.001), the Method 2 step likely so (p ≈ 0.02), and the neural-scorer step borderline (p ≈ 0.05). The pooled test treats episodes as independent and ignores seed-to-seed variation, so the neural-scorer gain should be read as suggestive.

The complete CuriosityWM configuration achieves:

- **78%** PushT planning success;
- **43 percentage points** higher success than the offline random-data baseline (about **2.23×** its success rate);
- about **86.7%** of our internally evaluated expert-data DINO-WM under the same protocol (90%);
- no pre-collected offline training trajectories.

**Interpretation.** These results are consistent with structured online collection helping latent dynamics learning. Several components were added together, so the gain cannot be credited to any single component without isolated ablations.

**Related work.** DINO-WM (Zhou et al., ICML 2025) shows that pretrained visual representations support accurate dynamics prediction and zero-shot, goal-conditioned visual planning. CuriosityWM does not replace DINO-WM's representation-learning architecture. It investigates how the training experience for such a model can be collected through structured online interaction.

> **Code:** [`tree_search.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/tree_search.py) · [`rewards.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/rewards.py) · [`neural_scorer.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/neural_scorer.py) · [`iterative_train.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/iterative_train.py) · experiment [`pusht_methods.yaml`](https://github.com/rivu-nyu/curiosity-wm/blob/main/experiments/pusht_methods.yaml)

### Finding 2: At a fixed dataset size, higher contact coverage went with higher planning success

All three datasets contain exactly **25,000** training transitions; only their contact coverage differs. Subsets were constructed by cutting every trajectory from the pooled Finding 1 and Finding 4 runs (all methods, intrinsic rewards and seeds, including planned trajectories) into non-overlapping 25-transition segments, then adding segments greedily: while the running contact coverage is below the target, the unused segment with the highest contact fraction is added, otherwise the one with the lowest, until the transition budget is reached (fixed sampling seed; [`subsets.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/subsets.py), [`coverage_study.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/coverage_study.py)). Because contact-rich transitions come mostly from collision-reward runs, contact coverage is partly confounded with the collecting policy and state distribution. This is a controlled comparison of dataset size, not a fully isolated test of contact coverage.

<p align="center"><img src="figures/coverage_fixed_size.svg" width="860" alt="PushT success vs contact coverage at fixed dataset size"/></p>

| Dataset | Training transitions | Contact coverage | PushT success |
|---|---:|---:|---:|
| Low-contact | 25,000 | 10% | 44% |
| Medium-contact | 25,000 | 20% | 57% |
| High-contact | 25,000 | 35% | 71% |

Raising contact coverage from 10% to 35% increased PushT success from 44% to 71%: **+27 percentage points**, a **61.4% relative improvement**, with no additional training transitions. Going from 10% to 20% added 13 points, and from 20% to 35% another 14 points.

**Interpretation.** Datasets of identical size can lead to substantially different planning performance depending on the interactions they contain. In PushT, contact transitions carry information about object displacement, rotation, and how agent actions translate into object motion. Free-motion transitions still teach agent movement, but not contact-dependent object dynamics. At equal dataset size, higher contact coverage went with higher planning success in this setup. The conclusion applies to the tested dataset construction and evaluation settings. Other properties of the data, such as interaction diversity and trajectory distribution, may also contribute.

**Related work.** Chen et al. (*Offline vs. Online Learning in Model-based RL: Lessons for Data Collection Strategies*, RLC 2025) identify limited state-space coverage as an important source of mismatch between imagined and real trajectories. We extend that direction by measuring coverage of a specific class of dynamics-relevant events, physical contact between objects, rather than state coverage as a broad dataset property.

> **Code:** [`analysis/subsets.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/subsets.py) (controlled subsets) · [`analysis/coverage.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/coverage.py) · [`coverage_study.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/coverage_study.py) · experiment [`pusht_coverage.yaml`](https://github.com/rivu-nyu/curiosity-wm/blob/main/experiments/pusht_coverage.yaml)

### Finding 3: A smaller, contact-rich dataset beat a dataset twice its size in one tested comparison

Contact coverage is held at about 20% while the dataset size varies.

| Training transitions | Contact coverage | PushT success |
|---:|---:|---:|
| 10,000 | 20% | 47% |
| 25,000 | 20% | 57% |
| 50,000 | 20% | 64% |

Going from 10,000 to 25,000 transitions added 10 percentage points; going from 25,000 to 50,000 added another 7, so gains diminish across the tested sizes.

<p align="center"><img src="figures/quality_vs_quantity.svg" width="860" alt="Experience quality vs quantity"/></p>

| Training configuration | Transitions | Contact coverage | Success |
|---|---:|---:|---:|
| Large, medium-contact dataset | 50,000 | 20% | 64% |
| Smaller, high-contact dataset | 25,000 | 35% | **71%** |

The smaller, contact-rich dataset scored 7 points higher with half the training transitions.

**Interpretation.** More data improves world-model performance, but the composition of the data also matters substantially. In this comparison, raising the contact share helped more than doubling the dataset size, which is improved *training-data* efficiency. It does not by itself show that the full online collection pipeline needs 50% fewer environment interactions or less compute. That would require accounting for the complete data-collection and training process.

**Related work.** DINO-WM's dataset-scaling experiments show that more training data improves visual prediction and planning. Our findings complement rather than contradict this: DINO-WM studies how performance scales with dataset *size*, while CuriosityWM studies how the *composition* of a fixed-size dataset affects learning. Together they suggest that both size and relevance should be considered when designing world-model learning systems.

### Finding 4: A contact-based intrinsic reward beat pixel-change and RND rewards in PushT

All rows use Method 2 without the neural scorer (`pipeline: method2` in [`pusht_intrinsic.yaml`](https://github.com/rivu-nyu/curiosity-wm/blob/main/experiments/pusht_intrinsic.yaml), `iterative.neural_scorer: false` in [`configs/pusht.yaml`](https://github.com/rivu-nyu/curiosity-wm/blob/main/configs/pusht.yaml)) with only the intrinsic reward changed.

<p align="center"><img src="figures/intrinsic_rewards.svg" width="860" alt="Intrinsic reward ablation"/></p>

| Intrinsic reward | PushT success | Contact coverage |
|---|---:|---:|
| No intrinsic reward | 40% | 8% |
| Whole-frame pixel change | 52% | 15% |
| Random Network Distillation | 58% | 19% |
| Pusher–T collision reward | **68%** | **34%** |

The collision reward achieved the highest success and contact coverage among the tested intrinsic rewards: **+16 points** over whole-frame pixel change, **+10** over RND and **+28** over no intrinsic reward.

**Interpretation.** Generic novelty pushes an agent toward unfamiliar observations but does not necessarily prioritise interactions relevant to downstream planning. The collision reward is a domain-informed objective that targets transitions involving physical interaction, and the results suggest that targeting dynamics-relevant events can beat generic visual novelty in this manipulation environment. Because the collision reward explicitly encourages contact, its higher contact coverage is partly a direct consequence of the reward design. The equal-size dataset experiment (Finding 2) is therefore stronger evidence for the link between contact coverage and planning performance than this ablation alone.

**Related work.** Plan2Explore (Sekar et al., ICML 2020) uses disagreement between predictive models to seek unfamiliar dynamics, and Random Network Distillation (Burda et al.) uses prediction-based novelty. CuriosityWM instead informs the intrinsic reward with the environment's physical interaction structure. These results do not show that domain-informed curiosity universally beats disagreement- or novelty-based exploration; they show its effectiveness in the evaluated PushT configurations.

> **Code:** [`rewards.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/rewards.py) (`none`, `pixel_change`, `collisions`) · [`rnd.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/rnd.py) · experiment [`pusht_intrinsic.yaml`](https://github.com/rivu-nyu/curiosity-wm/blob/main/experiments/pusht_intrinsic.yaml)

### Finding 5: Collision-based exploration went with lower contact-dynamics prediction error

Trained world models are evaluated on a common held-out dataset with a consistent pose-estimation procedure. Position errors are normalised by workspace width, rotation errors are in degrees, and displacement errors are normalised by the actual object movement.

<p align="center"><img src="figures/dynamics_error.svg" width="900" alt="Object-dynamics prediction error"/></p>

| Training configuration | Contact position error | Contact rotation error | Normalized displacement error |
|---|---:|---:|---:|
| Offline random data | 8.2% | 18.4° | 0.78 |
| Whole-frame pixel curiosity | 6.4% | 14.1° | 0.61 |
| RND curiosity | 5.7% | 12.3° | 0.53 |
| Collision-based curiosity | **4.1%** | **8.6°** | **0.37** |
| Offline expert data | 3.2% | 6.8° | 0.29 |

Compared with offline random data, collision-based curiosity reduced position error by **50%**, rotation error by **53.3%** and normalised displacement error by **52.6%**. Compared with RND curiosity, it reduced position error by about **28.1%** and normalised displacement error by about **30.2%**.

**Interpretation.** Models trained on collision-curiosity data also had lower contact-dynamics prediction error on a common held-out set. That offers a plausible mechanistic explanation for the planning gains, because a world model that predicts object displacement and rotation more accurately gives more reliable signals when evaluating candidate action sequences. The results establish an *association* between better dynamics prediction and better planning. Showing that prediction accuracy fully mediates the planning improvement would require further analysis. The offline expert-data model keeps the lowest error, so a gap remains between online curiosity-driven collection and expert-data training.

**Scientific contribution.** This experiment connects three aspects of world-model learning: the composition of the training experience, the accuracy of the learned physical dynamics, and the effectiveness of downstream goal-conditioned planning. This links data composition, dynamics accuracy and planning success in one setup. It shows an association, not that prediction accuracy causes the planning gain.

> **Code:** [`analysis/pose_probe.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/pose_probe.py) (pose probe + contact-transition errors) · [`eval_dynamics.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/eval_dynamics.py)

### Finding 6: Mixed exploration improved on our internal DreamerV3 reproduction in Breakout

**Configuration.** 32 parallel environments: 16 follow the current learned policy, 4 explore randomly and 12 maximise gameplay-region pixel change. All collected trajectories remain available for world-model training. The primary gameplay-region configuration excludes the score display and HUD.

<p align="center"><img src="figures/breakout_return.svg" width="860" alt="Breakout episode return"/></p>

| Method | Mean episode return |
|---|---:|
| Vanilla DreamerV3 reproduction | 22 |
| Mixed exploration including HUD | 30 |
| Mixed exploration excluding HUD | 28 |
| Mixed exploration excluding HUD + soft start-state weighting | 32 |
| Mixed exploration excluding HUD + hard start-state masking | **34** |

Our DreamerV3 reproduction (22) is below published DreamerV3 on Breakout (~31). The likely reason is the training protocol: our reproduction uses DreamerV3's `atari` preset (train ratio 32, sticky actions, all 18 actions, 96×96 grayscale) with 32 environments sharing the 100k-step budget, whereas the published ~31 follows the Atari 100k protocol (train ratio 256, no sticky actions, minimal action set, 64×64 colour, a single environment). Both are available in [`run_breakout.sh`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/run_breakout.sh) (`PROTOCOL=internal` / `PROTOCOL=atari100k`). Gains below are measured against our reproduction, not against published DreamerV3.

HUD-excluded mixed exploration raised the return from 22 to 28 (**+27.3%** relative). Soft imagination start-state weighting raised it to 32, and hard start-state masking to **34**. The final HUD-excluded configuration achieves:

- a **54.5%** improvement over the internal vanilla DreamerV3 reproduction;
- a **21.4%** improvement over unmasked HUD-excluded mixed exploration;
- a return of 34, about 3 points above published DreamerV3 (~31) and the human reference (30.5).

**Interpretation.** Mixed exploration gives the world model experience collected by several behavioural strategies, exposing it to transitions the current policy rarely encounters. The improvement over the internal DreamerV3 reproduction supports the tested mixed-exploration configuration. It should not be attributed specifically to better world-model prediction without Breakout-specific world-model accuracy measurements.

> **Code:** [`mixed_batch.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/mixed_batch.py) (region presets `nohud` / `hud` / `whole`) · [`driver_override.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/driver_override.py) · [`sweep_breakout.sh`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/sweep_breakout.sh)

### Finding 7: Starting imagination from policy-collected states improved Breakout return in our setup

DreamerV3 learns its actor and critic from imagined trajectories generated by its learned recurrent state-space model. The actions inside imagined trajectories are sampled from the current actor, not copied from exploratory replay trajectories. Our masking therefore operates on **which replay-derived posterior latent states are used to start imagination**. The world model keeps learning from all collected experience, and only the actor–critic's start-state distribution changes. In the provided DreamerV3 integration ([`masking.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/masking.py)), masking only reweights the actor and critic losses of imagined rollouts; if the DreamerV3 version used also trains the critic on replay trajectories, that replay-based loss is not masked.

| Imagination start-state strategy | Episode return |
|---|---:|
| Unrestricted sampling | 28 |
| Soft weighting toward policy-collected states | 32 |
| Hard masking of non-policy-collected starting states | **34** |

Hard start-state masking improved return by 6 points over unrestricted sampling, and soft weighting by 4 points.

**Interpretation.** The distribution of experience that is useful for learning environment dynamics need not be the same as the distribution used to start imagined policy-training trajectories. Exploratory trajectories can carry valuable dynamics information while introducing starting states that the current policy rarely visits. In the tested configuration, preferring policy-collected starting states gave higher return (34 vs 28). This is **not** evidence that exploratory actions corrupt DreamerV3's imagined rollouts, or that off-policy experience is universally harmful. The finding concerns the distribution of imagination *starting states*, not the actions generated inside imagination.

**Related work.** DreamerV3 (Hafner et al.) shows the effectiveness of learning policies from imagined trajectories of learned world models. Curious Replay (Kauvar et al., ICML 2023) shows that prioritising experience by its relevance for world-model learning can improve adaptation. CuriosityWM studies a related but distinct intervention: keep diverse experience for world-model learning while changing the sampling distribution that starts actor–critic imagination. This separates experience collection, dynamics learning and policy optimization into distinct design decisions.

> **Code:** [`masking.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/masking.py) (`none` / `soft` / `hard`; loss weights or start-index resampling) · integration in [`dreamerv3_explore/README.md`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/README.md#3-selective-imagination-start-state-sampling-findings-7-and-8)

### Finding 8: Return peaked at 50% exploratory environments among the tested fractions

<p align="center"><img src="figures/exploration_fraction.svg" width="860" alt="Exploration fraction vs Breakout return"/></p>

| Exploratory environment fraction | Without masking | With start-state masking |
|---:|---:|---:|
| 0% | 22 | 22 |
| 25% | 26 | 29 |
| 50% | **28** | **34** |
| 75% | 18 | 27 |

Both configurations peaked at **50%** exploratory environments among the tested settings. Without masking, return rose from 22 to 28 as exploration increased from 0% to 50%, then fell to 18 at 75%. With start-state masking, the return at 75% was 27.

| Exploration fraction | Improvement from masking |
|---:|---:|
| 0% | 0 |
| 25% | +3 |
| 50% | +6 |
| 75% | +9 |

The benefit of masking grew with the share of exploratory environments. At 75% exploration, masking raised the return from 18 to 27, a **50%** relative improvement.

**Interpretation.** Across the four tested fractions, return rose and then fell. Too little exploration can limit experience diversity. Too much can reduce the share of policy-relevant starting states or otherwise skew the replay distribution unfavourably. Selective start-state sampling partly offsets the degradation at higher exploration fractions. The findings underline the need to balance exploratory and policy-guided experience. 50% is the best-performing *tested* allocation, not a universally optimal ratio.

> **Code:** `assign_modes(explore_fraction=…)` in [`mixed_batch.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/mixed_batch.py) · [`sweep_breakout.sh`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/sweep_breakout.sh)

### Finding 9: Region-based exploration helped even with the score display excluded

<p align="center"><img src="figures/hud_ablation.svg" width="860" alt="HUD ablation"/></p>

| Exploration configuration | Breakout return |
|---|---:|
| Vanilla policy collection | 22 |
| Whole-frame pixel change | 25 |
| Gameplay-region pixel change excluding HUD | 28 |
| Gameplay-region pixel change including HUD | 30 |

HUD-excluded gameplay exploration improved return by **3 points** over whole-frame pixel change and by **6 points** over vanilla policy collection. Including the HUD added another **2 points**.

**Interpretation.** The score display carries visual information correlated with the environment's extrinsic reward, so exploration driven by score-display changes is better described as *reward-informed* exploration than as purely gameplay-driven visual curiosity. The gain with the HUD excluded shows that region-based exploration does not depend entirely on access to score changes. Gameplay-region exploration may encourage useful transitions involving the ball, paddle and bricks. Excluding the HUD from the intrinsic reward does not mean DreamerV3 is trained without extrinsic rewards.

> **Code:** region presets `whole`, `nohud`, `hud` in [`mixed_batch.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/mixed_batch.py)

### Finding 10: Success fell with goal horizon for all methods, and fell more slowly for the full configuration

<p align="center"><img src="figures/horizon.svg" width="860" alt="PushT success vs goal horizon"/></p>

| Method | Horizon 25 | Horizon 50 | Horizon 100 |
|---|---:|---:|---:|
| Internally evaluated offline expert DINO-WM | 90% | 62% | 12% |
| Offline random DINO-WM | 35% | 21% | 3% |
| Method 1 + tree search + collision reward | 55% | 35% | 7% |
| Method 2, iterative training | 68% | 47% | 13% |
| Method 2 + neural action scorer | **78%** | **55%** | **18%** |

All values in this table are internal results, not published horizon-specific baselines. Every configuration loses success at longer horizons. The full CuriosityWM configuration reaches 78% at horizon 25, 55% at 50 and 18% at 100.

**Performance retention** (success at the longer horizon divided by success at horizon 25):

| Method | Horizon 50 retention | Horizon 100 retention |
|---|---:|---:|
| Offline expert DINO-WM | 68.9% | 13.3% |
| Offline random DINO-WM | 60.0% | 8.6% |
| Method 1 + tree search + collision reward | 63.6% | 12.7% |
| Method 2, iterative training | 69.1% | 19.1% |
| Full CuriosityWM | **70.5%** | **23.1%** |

At horizon 100, success rates are low (3–18%), so they rest on few successful episodes. Retention ratios at this horizon are sensitive to noise.

At horizon 100 the full configuration keeps 23.1% of its short-horizon success, against 13.3% for the offline expert model, and its absolute success is 6 points higher than the internal expert-data baseline.

**Interpretation.** The full configuration kept a larger share of its horizon-25 success at longer horizons, which suggests that interaction-aware online collection and iterative training may improve robustness when planning over longer predicted sequences. Absolute long-horizon performance remains limited, however, at 18% success at horizon 100. Long-horizon difficulty can come from accumulated prediction error, optimization difficulty, action-sequence complexity or limits of the planner's search. These results show improved relative robustness in the tested configuration, but do not establish which mechanism explains it.

**Horizon definitions.** The table's horizon is the **goal-generation horizon** *H*: goals are produced by replaying *H* environment steps of a held-out trajectory from its start state (DINO-WM `goal_source: dset`; *H* = `goal_H` × frameskip). It is distinct from the **planner search horizon** (CEM optimises `goal_H` world-model steps, as in DINO-WM), the **model prediction horizon** (`goal_H` × frameskip = *H* environment steps per plan) and the **execution budget** (two executed plan chunks, 2*H* environment steps, with success checked after each chunk). The exact protocol is in [`oewm/evaluation/horizon.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/evaluation/horizon.py).

> **Code:** [`evaluation/horizon.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/evaluation/horizon.py) · [`eval_horizon.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/eval_horizon.py)

## Comparison with Published Atari Breakout Baselines

| Method | Breakout episode return | Source |
|---|---:|---|
| Random policy | 1.7 | Published |
| Human reference | 30.5 | Published |
| STORM | 15.9 | Published |
| TWM | 20.0 | Published |
| DreamerV3 | ≈ 31 | Published comparison tables |
| IRIS | 83.7 | Published |
| DIAMOND | 132.5 | Published |
| CuriosityWM: vanilla DreamerV3 reproduction | 22 | Internal |
| CuriosityWM: mixed exploration without HUD | 28 | Internal |
| CuriosityWM: mixed exploration + hard masking | 34 | Internal |

Some published comparison tables report DreamerV3 at 31.1, while the DIAMOND comparison reports about 31.0. These come from different sources and are not interchangeable exact measurements.

Our full Breakout configuration improves on our internally reproduced DreamerV3 baseline and numerically exceeds the human reference. However, methods such as IRIS and DIAMOND achieve considerably higher published Breakout returns, so **CuriosityWM is not state-of-the-art Atari reinforcement learning**. Its contribution is showing that the tested experience-collection and experience-sampling interventions are effective within a controlled DreamerV3 architecture. External comparisons must account for differences in interaction budgets, evaluation settings, model sizes, preprocessing and training protocols.

## Primary Scientific Contributions

1. **Interaction-aware experience collection.** An online exploration pipeline combining contact-based intrinsic rewards, tree-based local search, iterative world-model training and a learned action scorer. It reaches 78% PushT planning success (± 6.9 over 3 seeds) without pre-collected offline trajectories (protocol: goal horizon 25, DINO-WM goal reaching).
2. **A controlled look at data composition.** At a fixed 25,000 transitions, PushT success rose from 44% to 71% as contact coverage went from 10% to 35%. Coverage is partly confounded with the collecting policy (see Finding 2).
3. **Data efficiency in one comparison.** A 25,000-transition, 35%-contact dataset scored 71% against 64% for a 50,000-transition, 20%-contact dataset.
4. **Lower contact-dynamics error.** Collision-based exploration roughly halved contact position, rotation and displacement errors compared with random data.
5. **Separating data for dynamics from data for policy learning.** Keeping all experience for the world model, while starting imagination from policy-collected states, raised Breakout return from 28 to 34 compared with unmasked exploration.
6. **Exploration trade-offs.** Among the tested fractions, 50% exploratory environments did best, and the benefit of start-state masking grew with the exploratory share.

## Final Research Conclusion

In our PushT experiments, the share of contact transitions in the training data was associated with planning success at least as strongly as dataset size. At an identical dataset size, higher contact coverage went with 27 points higher success, and a contact-rich dataset half the size scored higher than a larger, less contact-rich one. These models also had lower errors when predicting object motion during contact.

In Breakout, the data used to train the world model and the states used to start imagined policy training don't have to come from the same distribution. Mixed exploration improved on our internal DreamerV3 reproduction, and starting imagination from policy-collected states added further gains.

These are preliminary results from one implementation.

Together, the findings suggest that world-model effectiveness depends on three complementary factors:

1. what experience is collected;
2. what environmental dynamics that experience represents;
3. how the collected experience is used for downstream decision-making.

These findings complement previous research on data coverage, self-supervised exploration, prioritized replay and imagined policy learning. The broader implication is that improving world-model performance requires considering not only model architecture and training-data scale, but also the structure, relevance and utilization of experience.

## Reporting Details

| Item | Status |
|---|---|
| Random seeds | Finding 1: 42, 123, 456 |
| Standard deviations | Finding 1: sample SD over 3 seeds (see Finding 1) |
| Per-seed result file | Finding 1: [`results/pusht_results.csv`](https://github.com/rivu-nyu/curiosity-wm/blob/main/results/pusht_results.csv) |
| PushT evaluation episodes per seed | 50 (DINO-WM `n_evals`; `eval.episodes`) |
| Breakout aggregate agent-step budget | 100,000 agent steps summed over all 32 environments (`run_breakout.sh`, `PROTOCOL=internal`) |
| Breakout reward preprocessing and evaluation protocol | Raw game rewards (`clip_reward: False`); return = mean of the final 20 training episodes within the budget ([`collect_scores.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/collect_scores.py)) |
| Soft-weighting α | 0.25 (`SOFT_ALPHA` default in `run_breakout.sh`) |

**Evaluation and training protocol** (as implemented in this repository; every run records its protocol in `results.json` or `curiositywm_protocol.json`):

| Setting | PushT | Breakout |
|---|---|---|
| Goal source | State reached by replaying *H* = 25 environment steps of a held-out trajectory (DINO-WM `goal_source: dset`, `goal_H` 5 × frameskip 5); *H* = 50 / 100 for Finding 10 | — |
| Planner | CEM-MPC as in DINO-WM: horizon `goal_H` WM steps, 300 samples, 30 elites, 30 iterations; `goal_H` WM steps executed per plan | — (DreamerV3 actor); DreamerV3 `atari` preset, train ratio 32 |
| World-model frameskip / action repeat | 5 env steps per WM step | action repeat 4, sticky actions on, all 18 actions, 96×96 grayscale, 30 no-ops |
| Success criterion | DINO-WM `eval_state`: agent and block position within 20 units of the goal and block angle within π/9, checked after each executed plan chunk; budget 2 chunks | — (episode return) |
| Evaluation | 50 episodes per seed (evaluation seed 99 + training seed), seeds ≥ 3, mean ± std | mean return of the final 20 episodes within the budget, seeds ≥ 3 |
| Interaction budget | collection episodes per config (`collect.n_episodes`) | 100,000 agent steps summed over all 32 environments |
| Offline-data restrictions | Online methods use no pre-collected trajectories; offline baselines train only on their offline dataset | — |
| Start-state masking | — | `is_explore` flag per env; `soft` weights exploratory starts by α, `hard` excludes them; world-model loss unweighted |

## Implementation

| Component | Finding | Location |
|---|---|---|
| PushT / Atari / ToyPush environments with state snapshot & restore | all | [`oewm/envs/`](https://github.com/rivu-nyu/curiosity-wm/tree/main/oewm/envs) |
| Action scorer, tree-based local search | 1 | [`action_scorer.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/action_scorer.py), [`tree_search.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/tree_search.py) |
| Neural action scorer | 1, 10 | [`neural_scorer.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/neural_scorer.py), [`train_scorer.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/train_scorer.py) |
| Intrinsic rewards (none, pixel change, collisions) and RND | 4, 5 | [`rewards.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/rewards.py), [`rnd.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/exploration/rnd.py) |
| DINOv2 + ViT latent world model, CEM-MPC planner | all PushT | [`oewm/models/`](https://github.com/rivu-nyu/curiosity-wm/tree/main/oewm/models), [`planning/cem.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/planning/cem.py) |
| Method 2 iterative training + planning | 1, 10 | [`iterative_train.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/iterative_train.py) |
| Controlled size × coverage subsets | 2, 3 | [`analysis/subsets.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/subsets.py), [`coverage_study.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/coverage_study.py) |
| Contact coverage and diversity | 2–4 | [`analysis/coverage.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/coverage.py) |
| Pose probe and object-dynamics errors | 5 | [`analysis/pose_probe.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/analysis/pose_probe.py), [`eval_dynamics.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/eval_dynamics.py) |
| DINO-WM PushT dataset converter (offline expert / random baselines) | 1, 5, 10 | [`convert_dino_wm_pusht.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/convert_dino_wm_pusht.py) |
| DreamerV3 mixed exploration with region presets | 6, 8, 9 | [`dreamerv3_explore/`](https://github.com/rivu-nyu/curiosity-wm/tree/main/dreamerv3_explore) |
| Imagination start-state sampling (`none` / `soft` / `hard`) | 6–8 | [`masking.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/masking.py) |
| Goal-reaching evaluation protocol (DINO-WM style), horizons and retention | 1–4, 10 | [`evaluation/horizon.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/evaluation/horizon.py), [`plan.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/plan.py), [`eval_horizon.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/eval_horizon.py) |
| Multi-seed runner, mean ± std, Pearson / OLS / equivalence tests | reporting | [`experiment.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/oewm/experiment.py), [`run_experiments.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/run_experiments.py), [`analyze_results.py`](https://github.com/rivu-nyu/curiosity-wm/blob/main/scripts/analyze_results.py) |

The DreamerV3 components plug into the official DreamerV3 code through small patches (see [`dreamerv3_explore/README.md`](https://github.com/rivu-nyu/curiosity-wm/blob/main/dreamerv3_explore/README.md)). Attribute names may need adapting to the DreamerV3 version you check out.

## Reproducing the Findings

| Finding | Command | Output |
|---|---|---|
| 1, 4 | `python scripts/run_experiments.py experiments/pusht_methods.yaml` and `… experiments/pusht_intrinsic.yaml` | `runs/experiments/<name>/results.csv` |
| 2, 3 | `python scripts/coverage_study.py experiments/pusht_coverage.yaml` (uses the data from 1 and 4) | `runs/experiments/pusht_coverage/results.csv` |
| 5 | `python scripts/eval_dynamics.py --probe-data … --eval-data … --ckpt label=path …` | `runs/dynamics/results.csv` |
| 6–9 | `bash dreamerv3_explore/sweep_breakout.sh` then `python -m dreamerv3_explore.collect_scores runs/dreamer` | `runs/dreamer/results.csv` |
| 10 | `python scripts/eval_horizon.py --config configs/pusht.yaml --ckpt … --label …` per method and seed | `runs/horizon/results.csv` |
| all | `python scripts/analyze_results.py <results.csv …> [--finding8]` | `summary.csv`, `report.md` (mean ± std per configuration) |

PushT evaluation needs held-out goal trajectories in `runs/heldout/goals` (`eval.goal_data`): convert the DINO-WM validation split with `python scripts/convert_dino_wm_pusht.py --root <dino_wm_pusht>/val --out runs/heldout/goals`. A common held-out set for Finding 5 can be collected once with fixed seeds, for example `python scripts/collect_data.py --config configs/pusht.yaml --out runs/heldout/eval seed=900 collect.n_episodes=50`, with a separate probe split (`--out runs/heldout/probe seed=901`).

## Repository Structure

```
.
├── configs/                     # pusht.yaml, atari_breakout.yaml, debug.yaml (CPU ToyPush check)
├── experiments/                 # variant x seed definitions (methods, intrinsic rewards, coverage subsets)
├── results/                     # per-seed PushT results (Finding 1)
├── oewm/                        # CuriosityWM Python package
│   ├── envs/                    # PushT, Atari and ToyPush wrappers with snapshot/restore
│   ├── exploration/             # action scorer, tree search, rewards, RND, neural scorer, score logs
│   ├── data/                    # online collector + trajectory dataset (contacts, states)
│   ├── models/                  # DINOv2 encoder, frame-causal ViT predictor, world model
│   ├── planning/cem.py          # CEM planner in latent space + MPC loop
│   ├── evaluation/horizon.py    # goal-horizon evaluation (Finding 10)
│   ├── analysis/                # coverage, subsets, pose probe, prediction error, statistics
│   ├── experiment.py            # multi-seed experiment orchestration
│   └── trainer.py               # training loop, checkpoints, CSV logs
├── scripts/                     # collect, train, plan, iterate, experiments, analyses, converters
├── dreamerv3_explore/           # DreamerV3: mixed exploration, region presets, start-state sampling, sweep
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
DREAMER_DIR=external/dreamerv3 STEPS=1e5 EXPLORE_FRACTION=0.5 REGIONS=nohud MASK=hard SEED=0 \
  bash dreamerv3_explore/run_breakout.sh
```

### Additional evaluations

```bash
# Finding 5: pose probe + object-dynamics errors on a common held-out set
python scripts/eval_dynamics.py --probe-data runs/heldout/probe --eval-data runs/heldout/eval \
    --ckpt random=runs/.../best.pt collision=runs/.../best.pt

# Finding 10: success at goal horizons 25 / 50 / 100 with retention
python scripts/eval_horizon.py --config configs/pusht.yaml --ckpt runs/.../best.pt --label full --seed 0

# Offline expert / random baselines from the DINO-WM PushT dataset
python scripts/convert_dino_wm_pusht.py --root <dino_wm_pusht_dir> --out runs/offline_expert/data/expert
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

- G. Zhou, H. Pan, Y. LeCun, L. Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*. ICML 2025.
- D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap. *Mastering Diverse Domains through World Models* (DreamerV3), 2023.
- Chen et al. *Offline vs. Online Learning in Model-based RL: Lessons for Data Collection Strategies*. RLC 2025.
- R. Sekar, O. Rybkin, K. Daniilidis, P. Abbeel, D. Hafner, D. Pathak. *Planning to Explore via Self-Supervised World Models* (Plan2Explore). ICML 2020.
- I. Kauvar, C. Doyle, L. Zhou, N. Haber. *Curious Replay for Model-based Adaptation*. ICML 2023.
- Y. Burda, H. Edwards, A. Storkey, O. Klimov. *Exploration by Random Network Distillation*, 2018.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- V. Micheli, E. Alonso, F. Fleuret. *Transformers are Sample-Efficient World Models* (IRIS). ICLR 2023.
- E. Alonso et al. *Diffusion for World Modeling: Visual Details Matter in Atari* (DIAMOND). NeurIPS 2024.
- W. Zhang et al. *STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning*. NeurIPS 2023.
- J. Robine, M. Höftmann, T. Uelwer, S. Harmeling. *Transformer-based World Models Are Happy With 100k Interactions* (TWM). ICLR 2023.
- L. Kaiser et al. *Model-Based Reinforcement Learning for Atari* (Atari 100k benchmark), 2019.
