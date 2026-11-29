# Inducing Exploration in DreamerV3

This folder adds the **mixed policy/exploration interaction batch** from Section 2.3 of the
report to the official [DreamerV3](https://github.com/danijar/dreamerv3) implementation.

| Env indices | Mode | Action |
|---|---|---|
| 0 – 15 | `policy` | sampled from the DreamerV3 actor (unchanged) |
| 16 – 19 | `random` | uniform over the full Atari action space (`0`–`17`) |
| 20 – 31 | region explorers | greedy one-step lookahead maximising pixel change in a screen region |

The 12 region explorers follow a **region preset** (`REGIONS` / `CURIOSITYWM_REGIONS`):

| Preset | Regions | Notes |
|---|---|---|
| `nohud` (primary) | 6 × `middle` (bricks), 6 × `lower` (paddle/ball) | gameplay only; score/lives HUD excluded |
| `hud` | 4 × `middle`, 4 × `lower`, 4 × `upper` (score) | score changes are reward-correlated → reward-informed exploration |
| `whole` | 12 × `full` | whole-frame pixel change (generic visual novelty) |

All collected trajectories are used for world-model training. Excluding the HUD from the intrinsic reward does **not** remove extrinsic rewards from DreamerV3's training.

## Files

| File | Purpose |
|------|---------|
| `mixed_batch.py` | Mode assignment (`assign_modes`), region pixel-change reward, `GreedyRegionExplorer` (ALE `cloneState`/`restoreState` lookahead), `MixedBatchActor` for Gymnasium envs |
| `driver_override.py` | `DriverActionOverride`: plugs into DreamerV3's driver so the replay buffer stores the **executed** action |
| `demo_mixed_batch.py` | Stand-alone demo on Gymnasium Atari (no DreamerV3 needed) |
| `masking.py` | Selective imagination masking: per-env `is_explore` flag + actor/critic loss weights |
| `run_breakout.sh` | Launches DreamerV3 training on Breakout with 32 envs |
| `sweep_breakout.sh` | Exploration fraction × masking × seeds sweep (Findings 5–7) |
| `collect_scores.py` | Parses DreamerV3 `metrics.jsonl` logs into a results CSV |

## 1. Quick demo (no DreamerV3)

```bash
pip install -r requirements.txt
python -m dreamerv3_explore.demo_mixed_batch --envs 32 --steps 500 --gif-dir runs/dreamer_demo
```

This prints per-mode return and region pixel-change statistics, and saves one GIF per mode.

## 2. Integrate with DreamerV3

```bash
mkdir -p external && git clone https://github.com/danijar/dreamerv3 external/dreamerv3
pip install -r external/dreamerv3/requirements.txt   # JAX + DreamerV3 deps (see their README for GPU)
```

Open `external/dreamerv3/embodied/core/driver.py` and make two small changes:

```python
# (a) at the top of the file
from dreamerv3_explore import DriverActionOverride

# (b) in Driver.__init__, after self.envs / self.length are created
self._override = DriverActionOverride(
    envs=None if self.parallel else self.envs,   # greedy modes need in-process envs
    num_envs=self.length)                        # action count from CURIOSITYWM_NUM_ACTIONS

# (c) in Driver._step, right after the policy call
acts, outs, self.carry = self.policy(self.carry, obs, **self.kwargs)
acts = self._override(acts, obs)                 # <-- add this line
```

Because the override happens **before** `trans = {**obs, **acts, ...}` is sent to the replay
buffer, the world model learns from the actions that were really executed.

> **Note.** The greedy region modes need direct access to each env's ALE handle, i.e. the
> envs must run in-process (non-parallel driver). With parallel (subprocess) envs those
> modes automatically fall back to uniform random actions and a message is printed.
> Attribute names inside DreamerV3 may differ between versions; adjust `self.length` /
> `self.parallel` / the policy call to match your checkout.

## 3. Selective imagination start-state sampling (Findings 7 and 8)

DreamerV3 trains its actor and critic on imagined trajectories that **start** from posterior
latent states of replayed sequences; the actions inside imagination are sampled from the
current actor. We keep all experience for world-model learning and only change which
replayed states start imagination (`MASK` / `CURIOSITYWM_MASK`):

| Mode | Start-state distribution |
|---|---|
| `none` | unrestricted: every replayed state (vanilla DreamerV3) |
| `soft` | policy-collected states weight 1, exploratory states weight α (`SOFT_ALPHA`, default 0.25) |
| `hard` | exploratory states excluded |

**(a) Tag every env with its exploration flag.** In `dreamerv3/main.py`, inside `make_env`
(which receives the env `index`), wrap the env before returning it:

```python
from dreamerv3_explore import wrap_env_for_index
env = wrap_env_for_index(env, index, num_envs=config.run.envs)   # adds obs['is_explore']
```

Keep the flag out of the model inputs: restrict the encoder/decoder keys to the image
(e.g. `--enc.spaces image --dec.spaces image`; option names differ between DreamerV3
versions, so use the key filter of your checkout).

**(b) Apply the start-state distribution.** In `dreamerv3/agent.py`, where imagination
starts are taken from the replayed posterior states (`(B, T)` flattened to `B*T` starts),
either weight the per-start actor and critic losses:

```python
from dreamerv3_explore import start_state_weights, mask_mode_from_env
from dreamerv3_explore.masking import soft_alpha_from_env, mask_target_from_env
import jax.numpy as jnp

is_explore = data['is_explore'].reshape(-1)                       # one flag per start state
w = start_state_weights(is_explore, mask_mode_from_env(), soft_alpha_from_env(),
                        mask_target_from_env(), xp=jnp)
actor_loss  = (actor_loss  * w['actor'][:, None]).mean()          # (starts, horizon) losses
critic_loss = (critic_loss * w['critic'][:, None]).mean()
```

or resample the start indices with the same probabilities using
`sample_start_indices(is_explore, n, mode, alpha)`. Weights are renormalised to mean 1. The
world-model loss is never weighted.

## 4. Train

```bash
# one run: 50 % exploration, gameplay regions (HUD excluded), hard start-state masking, seed 0
DREAMER_DIR=external/dreamerv3 STEPS=1e5 EXPLORE_FRACTION=0.5 REGIONS=nohud MASK=hard SEED=0 \
  bash dreamerv3_explore/run_breakout.sh
```

`run_breakout.sh` passes every score-relevant setting explicitly and writes them to
`<logdir>/curiositywm_protocol.json`. `PROTOCOL` selects the base preset:

| Setting | `internal` (our reproduction) | `atari100k` (published DreamerV3 protocol) |
|---|---|---|
| DreamerV3 preset / task | `atari` / `atari_breakout` | `atari100k` / `atari100k_breakout` |
| Train ratio | 32 | 256 |
| Sticky actions | on | off |
| Action set | all 18 | needed (4 for Breakout) |
| Observation | 96×96 grayscale | 64×64 colour |
| Action repeat / no-ops | 4 / 30 | 4 / 30 |
| Environments | 32 | 32 (published: 1) |

The only remaining difference from the published Atari 100k protocol under
`PROTOCOL=atari100k` is the 32 parallel environments that mixed exploration needs. `STEPS` is the agent-step budget **summed over all
32 environments** (reporting protocol: 100k). The exploration fraction and mask mode are
passed to the patched code through `CURIOSITYWM_EXPLORE_FRACTION`, `CURIOSITYWM_REGIONS`,
`CURIOSITYWM_MASK` and `CURIOSITYWM_SOFT_ALPHA`.

## 5. Findings 6–9 sweep and results

```bash
# every Breakout configuration in the main README, 3 seeds (see the header of the script)
bash dreamerv3_explore/sweep_breakout.sh

# mean return of the last 20 episodes within the 100k agent-step budget, then mean ± std
python -m dreamerv3_explore.collect_scores runs/dreamer --out runs/dreamer/results.csv
python scripts/analyze_results.py runs/dreamer/results.csv
```

| Variant name | Setting | README |
|---|---|---|
| `vanilla` | 0 % exploration (DreamerV3 reproduction) | F6, F8, F9 |
| `explore50_nohud_none` | mixed exploration excluding HUD | F6, F7, F9 |
| `explore50_nohud_soft` | + soft start-state weighting | F6, F7 |
| `explore50_nohud_hard` | + hard start-state masking | F6, F7 |
| `explore50_hud_none` | mixed exploration including HUD | F6, F9 |
| `explore50_whole_none` | whole-frame pixel change | F9 |
| `explore{25,75}_nohud_{none,hard}` | exploration-fraction ablation | F8 |
