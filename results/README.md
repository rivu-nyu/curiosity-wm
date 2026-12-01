# Results

Per-seed results and run logs for the numbers reported in the main README. The
templates below define the expected columns; fill one row per (configuration, seed).
The aggregate table (mean ± std) is produced with:

```bash
python scripts/analyze_results.py results/pusht_results.csv results/breakout_results.csv --out results/
```

| File | Content | Findings |
|---|---|---|
| `pusht_results.csv` | PushT success per configuration and seed. Contains Finding 1 (5 methods × seeds 42, 123, 456; 50 episodes each). Run logs pending | 1–4 |
| `dynamics_results.csv` | Object-dynamics errors per configuration and seed (`template_dynamics_results.csv`) | 5 |
| `breakout_results.csv` | Breakout return per configuration and seed (`template_breakout_results.csv`) | 6–9 |
| `horizon_results.csv` | Success per goal horizon and seed (`template_horizon_results.csv`) | 10 |
| `logs/` | Training / evaluation logs referenced by the `run_dir` column | all |

Also record per configuration: training budget (environment interactions / agent steps),
evaluation episodes, wall-clock training time and, for Breakout, the reward preprocessing,
evaluation protocol and the soft-weighting α.
