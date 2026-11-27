# CuriosityWM: Online Exploratory World Models via Curiosity-Driven Data Collection

<p align="center"><em>Deep Decision Making and Reinforcement Learning — Final Project (NYU)</em></p>
<p align="center"><a href="https://rivu-nyu.github.io/curiosity-wm/">Project Page</a></p>

## Team Members

<table align="center">
  <tr>
    <td align="center"><strong>Jayesh Chaudhari</strong><br>jsc9903@nyu.edu</td>
    <td align="center"><strong>Satyam Kumar</strong><br>sk12075@nyu.edu</td>
    <td align="center"><strong>Varad Vijay Suryavanshi</strong><br>vs3273@nyu.edu</td>
    <td align="center"><strong>Rivujit Das</strong><br>rd3681@nyu.edu</td>
  </tr>
</table>

## Contents
- [Introduction](#1-introduction)
- [Proposed Methodology](#2-proposed-methodology)
  - [Method 1 : Online Exploratory World Model](#21-method-1--online-exploratory-world-model)
    - [Actions Scorer](#211-actions-scorer)
  - [Method 2 : Ideal WM](#22-method-2--ideal-wm)
  - [Inducing Exploration in Dreamer-V3](#23-inducing-exploration-in-dreamer-v3)
- [Results](#3-results)
- [Conclusion](#4-conclusion)
- [Future Directions](#5-future-directions)
- [Code: Repository Structure](#6-repository-structure)
- [How to Run](#7-how-to-run)

## 1. Introduction

Reinforcement learning (RL) has demonstrated significant advancements across a diverse range of domains, from strategic board games to sophisticated robotic control tasks. Nevertheless, purely model-free RL approaches typically demand extensive interaction data, face considerable challenges in dealing with environments with sparse or long-horizon rewards, and necessitate substantial hyperparameter tuning and retraining for each new task even within the same domain.

To mitigate these limitations, world models have emerged as an effective paradigm. A world model learns an internal representation of environmental dynamics, enabling agents to anticipate the future states resulting from a sequence of actions. Such models provide the capability for the agent to internally simulate or "imagine" future scenarios, significantly reducing reliance on inefficient trial-and-error interactions with the real environment.

Historically, many world models have operated directly within pixel-space, reconstructing raw images to predict future observations. However, this approach incurs substantial computational costs due to intensive image reconstruction requirements and frequently relies on complex diffusion-based models. Consequently, recent research has increasingly favored latent-space prediction, wherein models operate on compressed, low-dimensional representations of environmental states.

Recent innovations like DINO-WM utilize pretrained visual embeddings such as those derived from DINOv2 to construct task-agnostic latent dynamics models. These pretrained embeddings eliminate the computational overhead associated with pixel reconstruction entirely, enabling more efficient prediction and planning. Moreover, models such as DINO-WM exhibit significant generalization capabilities across varying task configurations and environments, even in the absence of explicit reward supervision. This advancement underscores the potential of latent-space world models to address fundamental RL challenges, thereby advancing efficiency, generalization, and adaptability in reinforcement learning.

## 2. Proposed Methodology

### 2.1 Method 1 : Online Exploratory World Model

We try to work on these two recent methods and try to solve the issues in these methods. DINO-WM assumes having access to offline datasets with sufficient state-action coverage, which can be challenging to obtain for highly complex environments, and it also not the approach that humans would generally take while performing a task if you are play a game you would just know the basic rules or maybe not even that and start playing by taking random actions and making your understanding of the games dynamics better overtime. So we try to collect data using various exploration strategies. This data is mixed with optimal paths (reward maximizing actions) and suboptimal paths (for exploration) and trained on WM. These explorations strategies will involve maximising reward and reward would be of different types and would vary across environments.

Our data collection would look like following:
- Start from state S<sub>0</sub>
- Say n possible actions, use action_scorer to get optimal action, take the best exploratory action based on the exploration reward aside from the optimal action
- Build a short suboptimal exploratory path
- Train WM on both optimal path and suboptimal paths

> **Code:** [`oewm/data/collector.py`](oewm/data/collector.py) · [`scripts/collect_data.py`](scripts/collect_data.py)

#### 2.1.1 Actions Scorer

The reward strategies can be broadly categorized into extrinsic, intrinsic, hybrid, and hierarchical rewards. In our case the intrinsic reward strategies seem to be relevant so we try to work on them. We implement exploration/curiosity based reward strategies. Examples of these strategies in the pushT environment can be increasing the number of collisions between the pusher robotic arm and the T block, increasing pixel to pixel change in the environment per step.

<p align="center">
  <img src="docs/images/arrow1.png" width="900" alt="Optimal and suboptimal paths"/>
</p>
<p align="center"><strong>Figure 1: Blue: optimal path (according to some action_scorer); red: suboptimal paths.</strong></p>

<p align="center">
  <img src="docs/images/as.png" width="500" alt="Action scorer"/>
</p>
<p align="center"><strong>Figure 2: Action scorer.</strong></p>

In addition to global exploration strategies, we adopt a local exploration approach to effectively train and refine our world model. Specifically, starting from an identified optimal trajectory (represented by the dark blue line), we systematically explore additional nearby states within a defined local window. This local exploration involves investigating multiple alternative paths branching off from the current optimal trajectory.
Within this local exploration window, we calculate and evaluate rewards for all potential state-action pairs explored. Importantly, if any of these alternative paths within the local window yield a higher reward compared to the previously identified optimal path, the superior alternative path (represented by the light blue line) replaces the current optimal trajectory, becoming the new focus for exploration. This dynamic updating ensures continuous refinement and adaptation of the optimal path based on the most rewarding outcomes discovered through local exploration.
These locally explored suboptimal paths also provide diverse and valuable training data, enriching the world model's understanding by covering a broader range of environmental dynamics. This comprehensive exploration methodology enhances the predictive capability of our world model, significantly increasing policy robustness and adaptability to diverse and unforeseen environmental conditions.

<p align="center">
  <img src="docs/images/arrow2.png" width="500" alt="Tree based local search"/>
</p>
<p align="center"><strong>Figure 3: Tree based local search.</strong></p>

> **Code:** [`oewm/exploration/action_scorer.py`](oewm/exploration/action_scorer.py) · [`oewm/exploration/tree_search.py`](oewm/exploration/tree_search.py) · [`oewm/exploration/rewards.py`](oewm/exploration/rewards.py)

### 2.2 Method 2 : Ideal WM

The current approach in DINO-WM involves training the world model followed by planning, our proposed methodology integrates these stages into an iterative cycle. Initially, we perform an initial phase of world model training using exploration-derived data. Once the world model has acquired foundational dynamics knowledge, we proceed to a planning stage where optimized actions are computed. These optimized actions, derived from planning, are then incorporated back into further training of the world model, enriching its predictive capabilities and aligning its understanding closely with optimal decision-making patterns.

This iterative cycle consisting of alternating training and planning phases is repeated multiple times. Each iteration progressively refines the world model by continually incorporating the latest optimal actions identified during planning. This continuous feedback loop between planning and training ensures that the world model dynamically improves, effectively integrating strategic insights from planning into its predictive structure.

<p align="center">
  <img src="docs/images/EA.png" width="500" alt="Existing architecture"/>
</p>
<p align="center"><strong>Figure 4: Existing Architecture</strong></p>

<p align="center">
  <img src="docs/images/PA.png" width="500" alt="Proposed architecture"/>
</p>
<p align="center"><strong>Figure 5: Proposed Architecture</strong></p>

> **Code:** [`scripts/iterative_train.py`](scripts/iterative_train.py) · [`oewm/planning/cem.py`](oewm/planning/cem.py)

### 2.3 Inducing Exploration in Dreamer-V3

To test our hypothesis on Dreamer-V3, we modify the agent's policy method such that during environment interaction, the batch of actions is composed of both policy-driven and randomly sampled actions. The implementation details are as follows:

- **Batch Size**: We configure the system to use a batch size of 32 parallel environment instances.
- **Policy Sampling**: For the first 16 environments (instances 0 to 15), actions are sampled from the learned policy distribution, preserving the original behavior of DreamerV3.
- **Random Sampling**: For 4 environments (instances 16 to 19), actions are uniformly sampled from the full discrete action space (`0` to `17`, inclusive, for Atari).
- **Criteria Based on Middle Portion**: 4 instances (instances 20 to 23): Exploration reward based on pixel to pixel change of middle portion (breakout tile)
- **Criteria Based on Lower Portion**: 4 instances (instances 24 to 27): Exploration reward based on pixel to pixel change of lower part (disk movement change)
- **Criteria Based on Upper Portion**: 4 instances (instances 28 to 31): Exploration reward based on pixel to pixel change of uppermost part (score change)

This ensures that in each training step, 50% of actions reflect learned behavior, while 50% inject purely exploratory behavior.

> **Code:** [`dreamerv3_explore/`](dreamerv3_explore/) (see its [README](dreamerv3_explore/README.md) for integration with DreamerV3)

## 3. Results

### Results PushT (Method 1 DINO WM)

The DINO WM results on the PushT environment reveal several limitations. Our use of greedy techniques to select optimal and exploratory actions fails to produce diverse or effective trajectories, which hampers the model's ability to learn the environment's dynamics comprehensively. While the greedy approach does encourage frequent interactions between the Pusher and the T block leading to effective learning of those specific dynamics, it neglects other critical patterns. For example, interactions where the Pusher approaches the T block, pushes it, then retreats and re-engages from a different angle are poorly represented and thus not well learned. To effectively replace the offline world model training proposed in the original DINO WM paper, we require a more robust action selector module capable of generating diverse trajectories that capture a broader range of interaction dynamics.

<p align="center">
  <img src="docs/gifs/output_final_0_failure-ezgif.com-video-to-gif-converter.gif" width="330" alt="PushT Method 1 rollout"/>
  <img src="docs/images/M1Dino.png" width="530" alt="PushT Method 1 loss"/>
</p>

### Results Atari (Method 1 DINO WM)

In the Atari Breakout environment, rewards are extremely sparse, making effective learning challenging. We attempted to capture meaningful interactions by inducing changes across different regions of the environment. However, both greedy and random exploration strategies perform poorly in this setting. The ball's interactions are infrequent in the collected trajectories, as it often falls without meaningful engagement, preventing the world model from observing reward-generating behaviors. Additionally, tree-based reward selection fails to identify action sequences that align the paddle directly beneath the ball, which is crucial for success. Furthermore, other approaches that perform well on Atari games typically rely on training over a large number of epochs, a scale of computation we were unable to replicate.

<p align="center">
  <img src="docs/gifs/episode1-ezgif.com-video-to-gif-converter.gif" width="330" alt="Breakout Method 1 rollout"/>
  <img src="docs/images/M22.png" width="530" alt="Breakout Method 1 loss"/>
</p>

### Results PushT (Method 2 DINO WM)

PushT environment demonstrate incremental improvement over Method 1, with slightly more effective action behaviors emerging during planning. We can observe that iterative planning and improving world model on the planned actions helps in improving the world model by covering trajectories that were not covered. Still it continues to suffer from the same problem of non-ideal action selection as method 1. The absence of expert demonstrations continues to hinder the model's ability to learn accurate physical interactions, emphasizing the need for better-informed action selection strategies and more diverse training data to improve model performance in complex physical environments.

<p align="center">
  <img src="docs/gifs/output_final_2_failure-ezgif.com-video-to-gif-converter.gif" width="330" alt="PushT Method 2 rollout"/>
  <img src="docs/images/M2.png" width="510" alt="PushT Method 2 loss"/>
</p>

### Results (Inducing exploration in Dreamer-V3)

The primary reason our modified DreamerV3 model did not achieve the desired performance is the significantly reduced training duration. While the original DreamerV3 model was trained for 10^10 steps, our model was trained for only 10^5 steps, limiting its opportunity to thoroughly learn optimal policies. Additionally, introducing random trajectories as seed states for the imagination process inadvertently slowed policy convergence, as the model frequently imagined suboptimal or irrelevant scenarios. To address this, we propose masking these random and sub-optimal action instances during the imagination phase, ensuring the policy training focuses exclusively on trajectories derived from its learned distribution, potentially accelerating convergence and improving performance.

<p align="center">
  <img src="docs/gifs/episode1_gray-ezgif.com-video-to-gif-converter.gif" width="330" alt="DreamerV3 Breakout rollout"/>
</p>

Full-resolution videos: [Breakout (DINO-WM)](docs/videos/episode1.mp4) · [Breakout (DreamerV3)](docs/videos/episode1_gray.mp4)

## 4. Conclusion

This project was our attempt to push the boundaries of exploration in world model-based reinforcement learning. Our methods introduced structured randomness through curiosity-driven rewards and suboptimal action paths. We tried to bring agents closer to how humans naturally learn such as by exploring, making mistakes, and gradually improving.

We worked with both DINO-WM and DreamerV3, testing new ways to collect data and influence learning. While the results were mixed, they gave us meaningful insights. In DINO-WM our exploration strategies failed to get good trajectories and thus it did not give very good results. We need a much better exploration strategy to replace the offline world model training process with an online world model. With DreamerV3, our modifications yielded some decent results on Atari environments. However, a direct comparison with the original DreamerV3 requires significantly more training epochs, making conclusive evaluation computationally expensive.

In the end, even though we didn't hit perfect scores, this journey helped us better understand the balance between exploration and exploitation and how crucial smart exploration is for building better, more adaptable world models. There's still a lot to improve, but we believe this work sets the stage for deeper investigations into learning more from less, especially in complex, open-ended environments.

## 5. Future Directions

- Try a neural network–based action scorer.
- Improve the integration of planning with world model (WM) training and jointly optimize planning and world model.
- Evaluate across diverse environments to assess robustness and failure modes of the method.
- In Dreamer-V3 mask the random and sub-optimal action instances during the imagination phase.

## 6. Repository Structure

```
.
├── configs/
│   ├── pusht.yaml               # PushT: DINOv2 ViT-S/14 encoder, goal-image CEM planning
│   ├── atari_breakout.yaml      # Breakout: region pixel-change exploration, reward-head planning
│   └── debug.yaml               # tiny CNN-encoder config for a quick end-to-end sanity check
├── oewm/                        # Online Exploratory World Model package
│   ├── envs/                    # PushT + Atari wrappers with simulator snapshot/restore
│   ├── exploration/
│   │   ├── rewards.py           # optimal (task) + exploration (collisions, region pixel change) rewards
│   │   ├── action_scorer.py     # Fig. 2: optimal action + best exploratory action
│   │   └── tree_search.py       # Fig. 3: tree-based local search around the optimal path
│   ├── data/
│   │   ├── collector.py         # Method 1: online collection of optimal + suboptimal paths
│   │   └── dataset.py           # DINO-WM style (history, frameskip) training windows
│   ├── models/
│   │   ├── encoder.py           # frozen DINOv2 patch encoder (or small CNN)
│   │   ├── predictor.py         # ViT predictor with frame-causal attention
│   │   └── world_model.py       # action-conditioned latent WM (+ optional reward head)
│   ├── planning/cem.py          # CEM planner in latent space + MPC loop
│   ├── trainer.py               # training loop, checkpoints, CSV logs
│   └── utils.py
├── scripts/
│   ├── collect_data.py          # Method 1 — step 1: exploratory data collection
│   ├── train_wm.py              # Method 1 — step 2: train the world model
│   ├── plan.py                  # evaluate WM with CEM-MPC, save GIFs
│   └── iterative_train.py       # Method 2 — alternate training and planning
├── dreamerv3_explore/           # Section 2.3 — mixed exploration batch for DreamerV3
│   ├── mixed_batch.py
│   ├── driver_override.py
│   ├── demo_mixed_batch.py
│   ├── run_breakout.sh
│   └── README.md
├── docs/                        # project web page (GitHub Pages), figures, GIFs, videos
├── requirements.txt
└── pyproject.toml
```

## 7. How to Run

### 7.1 Installation

```bash
git clone https://github.com/rivu-nyu/curiosity-wm.git
cd curiosity-wm

python -m venv .venv && source .venv/bin/activate     # or: conda create -n oewm python=3.10
pip install -r requirements.txt
pip install -e .
```

- A CUDA GPU is strongly recommended for training with the DINOv2 encoder.
- DINOv2 weights are downloaded automatically by `torch.hub` on first use.
- Atari ROMs ship with `ale-py >= 0.9`; PushT comes from `gym-pusht`.
- **No dataset download is needed** — all training data is collected online by the exploration strategies.

### 7.2 Quick sanity check (CPU, ~minutes)

Uses a small CNN encoder and a few short PushT episodes:

```bash
python scripts/collect_data.py   --config configs/debug.yaml
python scripts/train_wm.py       --config configs/debug.yaml
python scripts/plan.py           --config configs/debug.yaml --ckpt runs/debug/checkpoints/best.pt
```

### 7.3 Method 1 — Online Exploratory World Model

**PushT**

```bash
# 1) collect optimal + suboptimal exploratory trajectories -> runs/pusht/data/explore/*.npz
python scripts/collect_data.py --config configs/pusht.yaml

# 2) train the DINO-WM style world model -> runs/pusht/checkpoints/{best,last}.pt
python scripts/train_wm.py --config configs/pusht.yaml

# 3) plan with CEM-MPC towards the goal image -> runs/pusht/eval/*.gif + results.json
python scripts/plan.py --config configs/pusht.yaml --ckpt runs/pusht/checkpoints/best.pt
```

**Atari Breakout**

```bash
python scripts/collect_data.py --config configs/atari_breakout.yaml
python scripts/train_wm.py     --config configs/atari_breakout.yaml
python scripts/plan.py         --config configs/atari_breakout.yaml --ckpt runs/breakout/checkpoints/best.pt
```

Choose the Breakout exploration criterion with `collect.explore_reward=`
`pixel_change_upper` (score), `pixel_change_middle` (bricks), `pixel_change_lower` (paddle/ball) or `pixel_change_full`.

### 7.4 Method 2 — Ideal WM (iterative training + planning)

```bash
python scripts/iterative_train.py --config configs/pusht.yaml
# reuse data collected by Method 1:
python scripts/iterative_train.py --config configs/pusht.yaml --skip-collect
```

Each iteration plans with the current WM, stores the executed (planned) trajectories in
`runs/pusht/data/planned_iter{k}/`, and fine-tunes the WM on all data so far. Per-iteration
returns and losses are written to `runs/pusht/iterative_history.json`.

### 7.5 Inducing Exploration in DreamerV3

```bash
# stand-alone demo of the 32-env mixed batch (no DreamerV3 needed)
python -m dreamerv3_explore.demo_mixed_batch --envs 32 --steps 500 --gif-dir runs/dreamer_demo

# full training: clone + patch the official DreamerV3 (3 lines, see dreamerv3_explore/README.md), then
DREAMER_DIR=external/dreamerv3 STEPS=1e5 bash dreamerv3_explore/run_breakout.sh
```

### 7.6 Configuration overrides

Every script accepts `key.subkey=value` overrides after the flags, e.g.

```bash
python scripts/collect_data.py --config configs/pusht.yaml collect.n_episodes=50 collect.n_branches=8
python scripts/train_wm.py     --config configs/pusht.yaml train.epochs=20 train.batch_size=16 model.encoder=cnn
python scripts/plan.py         --config configs/pusht.yaml --ckpt runs/pusht/checkpoints/best.pt plan.horizon=8
```

### 7.7 Outputs

| Path | Content |
|------|---------|
| `runs/<env>/data/explore/epXXXXX_opt.npz` | optimal trajectory of episode XXXXX (`obs`, `actions`, `rewards`, `kind`) |
| `runs/<env>/data/explore/epXXXXX_subYYY.npz` | suboptimal / exploratory branches of that episode |
| `runs/<env>/checkpoints/{best,last}.pt` | world-model checkpoints (frozen encoder weights are not stored) |
| `runs/<env>/checkpoints/train_log.csv` | per-epoch train/val losses |
| `runs/<env>/eval/episode*.gif`, `results.json` | planning rollouts and metrics |

## References

- G. Zhou, H. Pan, Y. LeCun, L. Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, 2024.
- D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap. *Mastering Diverse Domains through World Models* (DreamerV3), 2023.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
