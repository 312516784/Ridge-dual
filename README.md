# Ridge-dual: Incremental Computing for Air Quality Forecasting under Delayed Feedback

Ridge-dual updates a frozen regional air quality forecast as observations arrive. Each daily observation can verify forecasts from several earlier issue dates. The model updates the corresponding lead times while bounding changes in loss on earlier time blocks.

This repository accompanies *Incremental computing with bounded residual learning for regional air quality forecasting under delayed feedback*. The study covers six pollutants, eight overlapping windows and 30 daily forecast horizons.

## Verify the results on a CPU

From the repository root, use Python 3.12 and a fresh environment with write access to the working directory. The checks run offline after installation. Leave Python assertions enabled.

~~~sh
python -m pip install -r requirements.txt
python -B verify.py
python -B verify.py --full
~~~

| Command | What it checks |
| --- | --- |
| `python -B verify.py` | File hashes, incremental update tests, ten result checks and four ablation summaries recalculated from [daily aggregates](replay/matched.npz) |
| `python -B verify.py --full` | All checks above, 56 paired comparisons and intervals, and a refit of the three updating models from [daily sufficient statistics](replay/moments) |

The full run computes 52,848 daily states and checks 54,912 loss constraints. It uses NumPy 2.5.2 and SciPy 1.18.0. Other optimizer versions can produce different stopping points. To check one region, run `python -B replay/replay_heads.py --region east/NorthEast`.

## Trace a result to the paper

[Table values](table_values.csv) lists 269 rows from 25 tables, numbering the appendix tables consecutively after the main text. The paper rounds displayed values. Use the underlying files below to recompute differences.

| Paper | Evidence |
| --- | --- |
| Tables 1–4, Figs. 1–2 | [Window geometry](inputs/parent_geometry.csv), [land masks](inputs/masks.csv), [coverage](results/diagnostics/coverage.md), [base selection](inputs/base_selection.csv) and [update counts](results/diagnostics/update_counts.csv). The figures are schematics. |
| Tables 5–6 and 14, Fig. 3c | [Seasonal checks](results/seasonal), [probe dates](inputs/probe_calendar.csv) and [verified frames](results/diagnostics/verified_frames.csv) |
| Table 7 | [Ablation scores](replay/summary.csv), [paired differences](replay/paired.csv), [block losses](replay/history.csv), [window and pollutant scores](replay/cells.csv) and [interval sensitivity](gap_check.csv) |
| Table 8, Fig. 3a–b | [Runtime and memory](results/diagnostics/runtime.json). The update timings in the ablation summary cover the residual heads alone. |
| Tables 9–10, Fig. 4 | [Spatial readouts](results/exchange), [merged scores](results/diagnostics/spatial.csv) and [spatial sums](results/diagnostics/spatial_sums.csv) |
| Tables 11–12, 15–18 and 20–22, Figs. 3d and 5–6 | [Paired comparisons](results/comparators), [27-system ranking](results/roster), [validation rates](results/diagnostics/validation_rates.csv) and [rank sensitivity](results/diagnostics/rank_sensitivity.csv) |
| Table 19, Figs. 6d and 7–8 | [High concentrations](results/diagnostics/clean_p90.json), [lead scores](results/diagnostics/lead_scores.csv), [ozone](results/diagnostics/ozone.csv) and [warm scales](results/diagnostics/scales.csv) |
| Tables 13 and 23–25, Figs. 10–12 | [Eight stream interventions](results/stress), [rankings](results/diagnostics/perturbation_ranks.csv) and [high-target rankings](results/diagnostics/high_ranks.csv) |
| Figs. 9 and 13–17 | [Spatial cases](results/diagnostics/spatial_cases.csv), [coastal events](results/diagnostics/coast_high.csv), [shared PM2.5 sites](results/diagnostics/shared_pm25.csv), [first-lead RMSE maps](results/diagnostics/lead1_maps.npz) and [exclusions](results/diagnostics/exclusions.csv) |

## Model and evaluation

The [frozen predictor](inputs/frozen_reference.py) combines direct regression, seasonality and persistence. The [issue calendar](replay/day_clock.py) and [forecast features](replay/field_forecaster.py) determine what is available on each day. The [adapter](replay/matched_adapter.py) aggregates observations for the [incremental update](replay/asc_incremental.py) and [constrained solver](replay/solver.py).

The [matched comparison](replay/replay_heads.py) uses the same frozen forecasts for four variants. A applies zero correction. B fits unconstrained ridge regression. C clips the update radially. D applies Ridge-dual refinement and falls back to the feasible radial solution when necessary. The main comparison uses nonnegative projection. Half-consensus is a separate spatial readout.

Window scores count each owner of a shared site. Map scores average owners before scoring. Join [replay records](replay/protocol.json) to the [input inventory](inputs/model_inventory.csv) by region identifier because their row orders differ. Concentrations use µg/m³ except CO, which uses mg/m³. For each pollutant and window, high targets meet or exceed the 90th percentile from 2020–2022.

The 2024 evaluation is retrospective. [Development records](results/seasonal/arms.csv) document prior access to 2024 results. The replay enforces label timing within each run. The [paired intervals](gap_check.py) resample common target dates conditional on the archived trajectories. The 100,000-draw calculation checks sensitivity to the resampling budget.

## Data and field replay

The six daily CHAP products are listed in [Jing Wei’s catalogue](https://weijing-rs.github.io/product.html). [Input records](inputs/input_files.csv) identify variables, units and source filenames. The CPU checks use aggregated observations and errors. They cannot reconstruct the gridded concentrations.

Full field replay requires 48 processed NetCDF series, eight original land-mask files and eight matching frozen checkpoints. The concentration fields, checkpoint archives and third-party training pipelines are excluded. The original interpolation and mask construction could not be recovered. The [coverage audit](results/diagnostics/coverage.md) documents why downloading the source products alone does not recover the processed inputs.

With the original files, replace `DATA_ROOT` with the processed archive path and place the matching checkpoints at `input_weights/{side}/{corner}/best.npz`. The recorded field workflow used netCDF4 1.7.4 and PyTorch 2.11.0 with CUDA 12.8. Build the private archive at a new path. The builder verifies the input hashes and refuses to overwrite an existing file.

~~~sh
python -B inputs/audit_original_inputs.py DATA_ROOT --out audit --checkpoints input_weights
python -B inputs/frozen_reference.py DATA_ROOT --weights input_weights --out first_issue
python -B inputs/canonical_archive.py private_fields.npz --build DATA_ROOT
python -B replay/reproduce.py private_fields.npz new_replay
~~~

[Base fitting](inputs/fit_backbone.py) uses the 2020–2022 observations and 2023 validation data. A new fit can differ from the archived weights. The field driver checks the recorded digests before replay.
