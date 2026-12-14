# Training and checkpoint selection for the 22 other frozen comparators

The paper describes CauAir separately. Each method below was fitted independently in eight windows using 2020–2022 targets. Forecast training minimized masked MSE on standardized concentrations. After each epoch, validation used 2023 targets and averaged the six pollutant MSEs equally in physical units. Each window retained the first epoch attaining the lowest validation score and used those weights throughout 2024.

The runs used seed 2026, batch size one, AdamW and cosine annealing over a 30-epoch budget. The initial learning rate was 0.0002 and weight decay was 0.01, with three exceptions. Earthformer used 0.001 and 0.00001, respectively. PredRNN++ used a learning rate of 0.0001. ClimaX used weight decay of 0.0001. STKGformer-CHAP also used 200 steps of RotatE pretraining per window.

The table gives the range across windows, counting the first epoch as 1. “Full” means all eight runs completed 30 epochs. “Patience 4” means training stopped after four consecutive epochs without a strict improvement.

| Model | Stopping | Epochs run | Epoch selected |
|---|---|---:|---:|
| Air-DualODE | Full | 30 | 2–15 |
| AirGPT | Full | 30 | 1–10 |
| MGSFormer | Full | 30 | 11–26 |
| PatchTST | Full | 30 | 2–9 |
| PredFormer | Full | 30 | 2–6 |
| SimVP | Full | 30 | 1–18 |
| TimeMixer | Full | 30 | 16–30 |
| TopoFlow | Full | 30 | 3–14 |
| AirDDE | Patience 4 | 6–20 | 2–16 |
| ClimaX | Patience 4 | 6–15 | 2–11 |
| ConvLSTM | Patience 4 | 5–9 | 1–5 |
| Earthformer | Patience 4 | 5–7 | 1–3 |
| EncDecRNN | Patience 4 | 6–15 | 2–11 |
| iTransformer | Patience 4 | 5 | 1 |
| KSTGCN | Patience 4 | 5–18 | 1–14 |
| PredRNN++ | Patience 4 | 6–10 | 2–6 |
| SimpleCNN | Patience 4 | 8–20 | 4–16 |
| STKGformer-CHAP | Patience 4 | 5–10 | 1–6 |
| STTRE | Patience 4 | 5–12 | 1–8 |
| SwinLSTM | Patience 4 | 8–22 | 4–18 |
| Time-LLM | Patience 4 | 5–12 | 1–8 |
| UniST | Patience 4 | 7–18 | 3–14 |

All 176 selected checkpoint epochs matched the first validation minimum in the corresponding training history. One EncDecRNN run lacked a separate optimizer log. Its final checkpoint records the initial learning rate, weight decay and cosine schedule length. These records document the archived runs and do not establish convergence or equal tuning effort.
