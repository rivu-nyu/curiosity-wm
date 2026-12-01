# Results

Per-seed results for the numbers reported in the main README.

| File | Content | Finding |
|---|---|---|
| `pusht_results.csv` | PushT success per method and seed: 5 methods × seeds 42, 123, 456, 50 evaluation episodes each | 1 |

Mean ± sample standard deviation per method:

```bash
python scripts/analyze_results.py results/pusht_results.csv --out results/
```
