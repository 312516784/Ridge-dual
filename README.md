# Ridge-dual: Incremental Computing for Air Quality Forecasting under Delayed Feedback

Ridge-dual updates a regional air quality forecast when observations arrive. A single day of observations can verify one lead from each of up to 30 earlier forecasts. The model updates 720 residual coefficients per window and limits increases in loss on up to four earlier time blocks.

This repository accompanies *Incremental computing with bounded residual learning for regional air quality forecasting under delayed feedback*. It contains the model code, daily sufficient statistics, aggregate results and verification scripts. **Editors and peer reviewers can replay the incremental updates and verify the reported scores and paired intervals on a CPU without downloading CHAP data.** Recreating the gridded forecasts requires [additional inputs](#data-and-field-replay).

## Verify the results on a CPU

For peer review, download or clone this repository under the [Terms of use](#terms-of-use). Open a terminal in the repository root and use a fresh Python 3.12 environment. The scripts need a writable working directory and Python assertions enabled. After installation, they run offline.

~~~sh
python -m pip install -r requirements.txt
python -B verify.py --full
~~~

| Command | What it checks |
| --- | --- |
| `python -B verify.py` | [File checksums](SHA256SUMS), incremental update tests, ten result checks and four ablation summaries recalculated from [daily aggregates](replay/matched.npz) |
| `python -B verify.py --full` | All of the above, the 56 rows of [paired differences and intervals](gap_check.csv), and daily fits for B, C and D from [quadratic sufficient statistics](replay/moments) |

The full run computes 52,848 daily states and tests 54,912 loss constraints at a tolerance of 1e-9. The [pinned versions](requirements.txt) are NumPy 2.5.2 and SciPy 1.18.0. Optimizer versions can affect the stopping point. To replay the fits for one window, run `python -B replay/replay_heads.py --region east/NorthEast`.

The [fitting script](replay/replay_heads.py) uses the archived moments to update the coefficients. The [scoring script](replay/analyse.py) computes forecast errors from archived sums and counts. The CPU checks do not regenerate individual grid forecasts or retrain the comparison systems.

## How to interpret the results

We fitted the base predictors and estimated scaling statistics on 2020–2022 data. We used 2023 for checkpoint selection and the feedback-timing experiment. The 2024 replay covered six pollutants, eight overlapping windows and 30 daily forecast leads.

**The 2024 evaluation is retrospective.** We used the same clean 2024 replay to select the spatial readout and report its performance. [Development records](results/seasonal/arms.csv) document access to 2024 results. Within each replay, the [release clock](replay/day_clock.py) supplies observations to the learner only when they become available.

### Spatial readout selection

We compared [six readouts](results/exchange/readout_scores.csv) on the same signed Ridge-dual forecasts. Each candidate had to rank first overall against the same 26 competitors and place in the top two in at least 79 of 88 window–metric comparisons. [The selection rule](results/exchange/selection.json) favored the lowest mean rank, with lower mean window nRMSE breaking ties.

All six candidates qualified. Half-consensus and signed full-capacity exchange tied at a mean rank of 179/88. We selected half-consensus because its mean window nRMSE was lower (0.602 vs. 0.606). [Full averaging](results/diagnostics/spatial.csv) scored 0.600 as a separate reference outside the six candidates.

The [paired intervals](gap_check.py) resample common target dates in 30- or 60-day blocks, conditional on the archived forecasts. They do not capture uncertainty from readout selection or variation across training seeds. The 100,000-draw calculation checks sensitivity to the number of resamples.

### Comparisons in the paper

| Comparison | Systems and readout | Result |
| --- | --- | --- |
| [Clean 2024 benchmark](results/roster) | Ridge-dual, 23 frozen models and three online competitors under their benchmark configurations | Ridge-dual ranked first among 27 systems and won 78 of 88 window–metric comparisons. |
| [Eight stream interventions](results/stress/peer_scores.csv) | Ridge-dual, ADAPT-Z, COSA and STBP | Ridge-dual had the lowest nRMSE among the four adaptive systems in each intervention. |
| [Matched calibration ablation](replay/summary.csv) | Four trajectories on the same frozen predictor, with nonnegative projection as the primary readout | Projected nRMSE was 0.619 for A, 0.608 for B, 0.609 for C and 0.607 for D. Relative historical loss drift was 5.204% for B and 0.163% for D. |
| [Matched half-consensus](gap_check.csv) | CauAir, the frozen backbone A and Ridge-dual D under the same readout | Mean window nRMSE was 0.629663, 0.611614 and 0.601698, respectively. Updating the same backbone reduced nRMSE by 0.009916 (A minus D). |

The [frozen predictor](inputs/frozen_reference.py) combines direct regression, seasonality and persistence. The [forecast features](replay/field_forecaster.py) and [adapter](replay/matched_adapter.py) supply the [incremental update](replay/asc_incremental.py) and [constrained solver](replay/solver.py). A keeps the correction at zero. B fits unconstrained ridge regression. C clips the update radially. D adds dual refinement and retains the feasible radial solution if refinement fails to improve the objective.

Window scores count each owner of a shared site. Map scores average owners before scoring. Concentrations use µg/m³ except CO, which uses mg/m³. High targets meet or exceed the 2020–2022 90th percentile for the window and pollutant.

## Trace a result to the paper

The [table index](table_values.csv) lists 269 rows from 25 tables, numbering the appendix tables consecutively after the main text. The paper rounds displayed values. Use the underlying files below to recompute differences.

| Paper | Evidence |
| --- | --- |
| Tables 1–4, Figs. 1–2 | [Window geometry](inputs/parent_geometry.csv), [mask inventory](inputs/masks.csv), [coverage](results/diagnostics/coverage.md), [base selection](inputs/base_selection.csv) and [update counts](results/diagnostics/update_counts.csv). The figures are schematics. |
| Tables 5–6 and 14, Fig. 3c | [Seasonal checks](results/seasonal), [probe dates](inputs/probe_calendar.csv) and [verified frames](results/diagnostics/verified_frames.csv) |
| Table 7 | [Ablation scores](replay/summary.csv), [paired differences](replay/paired.csv), [block losses](replay/history.csv), [window and pollutant scores](replay/cells.csv) and [interval sensitivity](gap_check.csv) |
| Table 8, Fig. 3a–b | [Runtime and memory](results/diagnostics/runtime.json). The update timings in the ablation summary cover the residual heads alone. |
| Tables 9–10, Fig. 4 | [Spatial readouts](results/exchange), [selection criteria](results/exchange/selection.json), [merged scores](results/diagnostics/spatial.csv) and [spatial sums](results/diagnostics/spatial_sums.csv) |
| Tables 11–12, 15–18 and 20–22, Figs. 3d, 5 and 6a–c | [Paired comparisons](results/comparators), [matched differences](gap_check.csv), [27-system ranking](results/roster), [validation rates](results/diagnostics/validation_rates.csv) and [rank sensitivity](results/diagnostics/rank_sensitivity.csv) |
| Table 19, Figs. 6d and 7–8 | [High concentrations](results/diagnostics/clean_p90.json), [lead scores](results/diagnostics/lead_scores.csv), [ozone](results/diagnostics/ozone.csv) and [warm scales](results/diagnostics/scales.csv) |
| Tables 13 and 23–25, Figs. 10–12 | [Eight stream interventions](results/stress), [four-system scores](results/stress/peer_scores.csv), [rankings](results/diagnostics/perturbation_ranks.csv) and [high-target rankings](results/diagnostics/high_ranks.csv) |
| Figs. 9 and 13–17 | [Spatial cases](results/diagnostics/spatial_cases.csv), [coastal events](results/diagnostics/coast_high.csv), [shared PM2.5 sites](results/diagnostics/shared_pm25.csv), [first-lead RMSE maps](results/diagnostics/lead1_maps.npz) and [exclusions](results/diagnostics/exclusions.csv) |

## Data and field replay

We obtained the six daily ChinaHighAirPollutants (CHAP) products for 2020–2024 through [Jing Wei’s data catalogue](https://weijing-rs.github.io/product.html). See the [CHAP project documentation](https://chap-data.github.io/introduction.html) and [input inventory](inputs/input_files.csv) for product information, units and filenames.

Replaying the gridded forecasts requires 48 processed NetCDF series, eight original land-mask NetCDF files and eight matching frozen checkpoints. These files, the complete gridded forecasts and third-party training pipelines are excluded. The repository includes [mask arrays](results/diagnostics/support_mask.npz) and [exclusions](results/diagnostics/exclusions.csv). We could not recover the original remapping and land-mask construction procedures. The [coverage audit](results/diagnostics/coverage.md) explains why the source products alone cannot reconstruct the exact inputs. The fixed evaluation support uses coverage checks on four dates in 2024.

### With the original processed files

Replace `DATA_ROOT` with the processed archive path and place the checkpoints at `input_weights/{side}/{corner}/best.npz`. Join [replay records](replay/protocol.json) and the [model inventory](inputs/model_inventory.csv) by region identifier because the row orders differ. The recorded field environment used netCDF4 1.7.4 and PyTorch 2.11.0 with CUDA 12.8. Use fresh output paths. The archive builder validates the input hashes and refuses to overwrite an existing archive.

~~~sh
python -B inputs/audit_original_inputs.py DATA_ROOT --out audit --checkpoints input_weights
python -B inputs/frozen_reference.py DATA_ROOT --weights input_weights --out first_issue
python -B inputs/canonical_archive.py private_fields.npz --build DATA_ROOT
python -B replay/reproduce.py private_fields.npz new_replay
~~~

A new [base fit](inputs/fit_backbone.py) can differ from the archived weights. The field driver checks checkpoint digests before replay. The `code` field in [protocol.json](replay/protocol.json) is the digest recorded with the original experiment. Use [SHA256SUMS](SHA256SUMS) to verify the files in this release, including the [published replay driver](replay/reproduce.py).

## Terms of use

Editors and peer reviewers may download and run the authors' code and use the accompanying materials solely to verify the results reported in the associated paper. No other rights are granted by this notice. Third-party materials remain subject to their respective terms.
