# Calibrated Daily Cost Ranges for Cloud Servers

Code and result files for the paper "Calibrated Daily Cost Ranges for Cloud Servers: Why Summing Hourly Quantiles Is Unreliable".

| File | Purpose |
|---|---|
| `code/bbprep.py` | Cleans the Bitbrains fastStorage trace |
| `code/bb.py SEED [use]` | Main study on real servers; `use` switches to the usage price |
| `code/bbagg.py` | Summarizes the real-server runs |
| `code/az.py START END MODE` | Azure Functions study; MODE is `time`, `func` or `app` |
| `code/gen.py`, `code/syn.py SEED` | Simulated fleets |
| `code/crc_check.py` | Risk control on 300 simulated fleets |
| `code/models.py`, `code/conf.py` | Networks; conformal calibration and interval metrics |
| `code/agg.py` | Summary tables and figures |
| `results/` | Result files behind the numbers in the paper |

## Reproduce

The scripts read and write `../out`, `../bb` and `../azf` relative to `code/`. Rename or copy `results/` to `out/` to rebuild the summaries without rerunning.

1. `pip install numpy pandas scipy scikit-learn lightgbm torch matplotlib`
2. **Bitbrains** (GWA-T-12 fastStorage, Grid Workloads Archive): put the `2013-8` folder in `bb/raw/`. From `bb/` run `python ../code/bbprep.py`.
3. In `code/`: `for s in 0 1 2 3 4; do python bb.py $s; done`, then `for s in 0 1 2; do python bb.py $s use; done`, then `python bbagg.py`.
4. **Azure Functions 2021** (https://github.com/Azure/AzurePublicDataset, CC-BY): extract to `azf/`. In `code/`: `python az.py 0 10 time; python az.py 0 25 func; python az.py 0 20 app`.
5. Simulation: `for s in 0 1 2 3 4; do python syn.py $s; done; python crc_check.py`.

The traces are not included. No billing data is used: all costs are derived from assumed or published prices.
