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
| `run_breakout.sh` | Launches DreamerV3 training on Breakout with 32 envs |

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

## 3. Train

```bash
DREAMER_DIR=external/dreamerv3 STEPS=1e5 bash dreamerv3_explore/run_breakout.sh
```

`run_breakout.sh` runs `dreamerv3/main.py` with `--configs atari --task atari_breakout
--env.atari.actions all --run.envs 32`. Logs and checkpoints are written to `$LOGDIR`
(default `~/logdir/dreamer_explore/<timestamp>`); view them with TensorBoard or DreamerV3's
`scope` viewer.

## Future work: masking exploratory starts in imagination

`DriverActionOverride.policy_mask()` returns a boolean vector marking the policy-driven
envs. Using it to drop random/sub-optimal trajectories as imagination start states (so the
actor-critic trains only on its own distribution) is the follow-up suggested in the report.
