# Inducing Exploration in DreamerV3

This folder adds the **mixed policy/exploration interaction batch** from Section 2.3 of the
report to the official [DreamerV3](https://github.com/danijar/dreamerv3) implementation.

| Env indices | Mode     | Action                                                                 |
|-------------|----------|------------------------------------------------------------------------|
| 0 – 15      | `policy` | sampled from the DreamerV3 actor (unchanged)                           |
| 16 – 19     | `random` | uniform over the full Atari action space (`0`–`17`)                    |
| 20 – 23     | `middle` | greedy one-step lookahead maximising pixel change of the **brick wall** |
| 24 – 27     | `lower`  | greedy: maximise pixel change of the **paddle / ball** area            |
| 28 – 31     | `upper`  | greedy: maximise pixel change of the **score** bar                     |

50 % of every interaction batch follows the learned policy and 50 % is exploratory.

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
    num_envs=self.length, num_actions=18)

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

## 3. Selective imagination masking (Finding 6)

Exploratory experience stays in the replay buffer and trains the **world model** as usual;
masking only changes which imagined rollouts drive the **actor** (and optionally the critic).

**(a) Tag every env with its exploration flag.** In `dreamerv3/main.py`, inside `make_env`
(which receives the env `index`), wrap the env before returning it:

```python
from dreamerv3_explore import wrap_env_for_index
env = wrap_env_for_index(env, index, num_envs=config.run.envs)   # adds obs['is_explore']
```

Keep the flag out of the model inputs: restrict the encoder/decoder keys to the image
(e.g. `--enc.spaces image --dec.spaces image`; the option names differ between DreamerV3
versions — use the key filter of your checkout).

**(b) Weight the actor-critic loss.** In `dreamerv3/agent.py`, where the imagination
starts are taken from the replayed posterior states (shape `(B, T)` flattened to `B*T`
starts) and the per-start actor / critic losses are computed:

```python
from dreamerv3_explore import imagination_weights, mask_mode_from_env
import jax.numpy as jnp

is_explore = data['is_explore'].reshape(-1)                    # one flag per imagination start
w = imagination_weights(is_explore, mask_mode_from_env(), xp=jnp)
actor_loss  = (actor_loss  * w['actor'][:, None]).mean()       # per-start, per-horizon losses
critic_loss = (critic_loss * w['critic'][:, None]).mean()
```

The mode comes from `CURIOSITYWM_MASK` (`none`, `actor`, `actor_critic`); weights are
renormalised so the mean weight stays 1.

## 4. Train

```bash
# one run: 50 % exploration, actor masking, seed 0
DREAMER_DIR=external/dreamerv3 STEPS=1e5 EXPLORE_FRACTION=0.5 MASK=actor SEED=0 \
  bash dreamerv3_explore/run_breakout.sh
```

`run_breakout.sh` runs `dreamerv3/main.py --configs atari --task atari_breakout
--env.atari.actions all --run.envs 32`. `STEPS` is the agent-step budget **summed over all
32 environments** (reporting protocol: 100k). The exploration fraction and mask mode are
passed to the patched code through `CURIOSITYWM_EXPLORE_FRACTION` / `CURIOSITYWM_MASK`.

## 5. Findings 5–7 sweep and results

```bash
# vanilla (fraction 0), mixed exploration with/without masking, inverted-U sweep; 3 seeds
bash dreamerv3_explore/sweep_breakout.sh

# collect returns (mean of the last 20 episodes within the 100k budget) and aggregate
python -m dreamerv3_explore.collect_scores runs/dreamer --out runs/dreamer/results.csv
python scripts/analyze_results.py runs/dreamer/results.csv
```

| Variant name | Setting |
|---|---|
| `vanilla` | 0 % exploration (DreamerV3 reproduction) |
| `explore50_nomask` | 50 % exploration, no masking (Finding 5) |
| `explore50_mask_actor` | 50 % exploration + selective masking (Finding 6) |
| `explore{25,75}_…` | other points of the inverted-U sweep (Finding 7) |
