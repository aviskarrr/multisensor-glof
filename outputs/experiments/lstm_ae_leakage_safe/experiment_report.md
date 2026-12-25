# Leakage-safe LSTM Autoencoder experiment

## Protocol and safeguards

- New experiments only; no original checkpoint, scaler, data file, or seasonal output was modified.
- Existing standardized features and fixed scaler parameters were used. No scaler was refit.
- Satellite inputs with `s1_observed == 0` had VV/VH set to the standardized zero sentinel; with `s2_observed == 0`, NDWI/water area were set to zero. Flags, observed satellite values, climate/LST inputs, and existing masks were preserved.
- Sanitization counts over saved windows: training S1 missing months=0, S2 missing months=16,641; validation S1 missing months=4, S2 missing months=180. Each missing satellite value in those channels was replaced in memory.
- The robust masked loss replaces masked targets before subtraction, rejects non-finite observed targets/predictions, and rejects empty or non-binary masks. Three checks passed: finite observed targets, masked NaN/Inf targets including finite gradients, and rejection of non-finite observed targets.
- Split: 18,278 rolling 12-month windows from 2019-2022 for training; 494 one-year 2023 windows for validation/model selection. No 2024-2025 observations were used for selection.
- Architecture: existing one-layer LSTM encoder/decoder (9 inputs, 7 outputs), with explicit dropout p=0.2 on the latent representation before the decoder. Optimizer Adam, learning rate=0.001, batch size=256, max epochs=100, early-stop patience=10, gradient clip norm=1.0, seed=42. This explicit latent dropout is the only architecture change from the existing AE family.
- Checkpoints were saved as new files under `checkpoints/`. Existing checkpoints were inference-only exploratory references.

## Reconstruction comparison

Seasonal baseline validation MSE on the common four satellite features: **0.578547** across 23,344 valid satellite target elements. Seasonal-reference fallback counts by feature: `{"S2_NDWI_mean": 3, "S2_water_area_km2": 3, "VH_mean": 0, "VV_mean": 0}`.

| architecture      | best_epoch | best_epoch_train_loss | validation_mse_7_features | validation_mse_satellite_4_features | satellite_improvement_percent |
| ----------------- | ---------- | --------------------- | ------------------------- | ----------------------------------- | ----------------------------- |
| latent16_hidden48 | 31.00000   | 0.29640               | 0.30135                   | 0.42918                             | 25.81776                      |
| latent16_hidden64 | 43.00000   | 0.27258               | 0.29544                   | 0.42509                             | 26.52512                      |
| latent24_hidden64 | 34.00000   | 0.25306               | 0.27936                   | 0.41390                             | 28.45848                      |

Per-feature MSE and valid target counts:

| model                                  | feature              | mse     | valid_target_elements |
| -------------------------------------- | -------------------- | ------- | --------------------- |
| latent16_hidden48                      | S2_NDWI_mean         | 0.42303 | 5748                  |
| latent16_hidden48                      | S2_water_area_km2    | 0.68418 | 5748                  |
| latent16_hidden48                      | VV_mean              | 0.40411 | 5924                  |
| latent16_hidden48                      | VH_mean              | 0.21279 | 5924                  |
| latent16_hidden48                      | GPM_Precipitation_mm | 0.14650 | 5928                  |
| latent16_hidden48                      | ERA5_temp_C          | 0.07093 | 5928                  |
| latent16_hidden48                      | LST_mean_C           | 0.18322 | 5928                  |
| latent16_hidden64                      | S2_NDWI_mean         | 0.41326 | 5748                  |
| latent16_hidden64                      | S2_water_area_km2    | 0.68670 | 5748                  |
| latent16_hidden64                      | VV_mean              | 0.39963 | 5924                  |
| latent16_hidden64                      | VH_mean              | 0.20818 | 5924                  |
| latent16_hidden64                      | GPM_Precipitation_mm | 0.12847 | 5928                  |
| latent16_hidden64                      | ERA5_temp_C          | 0.07874 | 5928                  |
| latent16_hidden64                      | LST_mean_C           | 0.16859 | 5928                  |
| latent24_hidden64                      | S2_NDWI_mean         | 0.41391 | 5748                  |
| latent24_hidden64                      | S2_water_area_km2    | 0.67223 | 5748                  |
| latent24_hidden64                      | VV_mean              | 0.39604 | 5924                  |
| latent24_hidden64                      | VH_mean              | 0.18110 | 5924                  |
| latent24_hidden64                      | GPM_Precipitation_mm | 0.12178 | 5928                  |
| latent24_hidden64                      | ERA5_temp_C          | 0.05575 | 5928                  |
| latent24_hidden64                      | LST_mean_C           | 0.13077 | 5928                  |
| Seasonal naive (satellite, 4 features) | S2_NDWI_mean         | 0.71410 | 5748                  |
| Seasonal naive (satellite, 4 features) | S2_water_area_km2    | 0.80554 | 5748                  |
| Seasonal naive (satellite, 4 features) | VV_mean              | 0.56136 | 5924                  |
| Seasonal naive (satellite, 4 features) | VH_mean              | 0.24395 | 5924                  |

Per-lake satellite comparison uses each lake's own identical observed targets and denominators:

| model             | lakes_better_than_seasonal | lakes_compared | percent_lakes_better | mean_satellite_improvement_percent | median_satellite_improvement_percent |
| ----------------- | -------------------------- | -------------- | -------------------- | ---------------------------------- | ------------------------------------ |
| latent16_hidden48 | 428                        | 494            | 86.64                | 23.41                              | 26.45                                |
| latent16_hidden64 | 434                        | 494            | 87.85                | 24.70                              | 27.34                                |
| latent24_hidden64 | 447                        | 494            | 90.49                | 26.24                              | 28.33                                |

The 4-feature comparison uses the same 2023 satellite observations, masks, and denominator for the LSTM and monthly 2019-2022 seasonal-mean baseline. It is a reconstruction/reference-error comparison, not a causal forecasting test. All seven-feature model losses are reported separately because the seasonal baseline does not model climate/LST features.

## Post-selection 2024-2025 reconstruction check

After model selection, each corrected checkpoint was evaluated on one non-overlapping annual window per lake in 2024 and 2025. These results were not used for selection. Seasonal baseline MSE is shown only for its four satellite features; the CSV also contains per-feature counts and MSE. This is an unlabeled reconstruction check, not an independent anomaly-detection benchmark.

| model                                  | year | feature                  | mse     | valid_target_elements |
| -------------------------------------- | ---- | ------------------------ | ------- | --------------------- |
| Seasonal naive (satellite, 4 features) | 2024 | ALL_4_SATELLITE_FEATURES | 0.65342 | 22812                 |
| latent16_hidden48                      | 2024 | ALL_7_FEATURES           | 0.32052 | 40596                 |
| latent16_hidden48                      | 2024 | ALL_4_SATELLITE_FEATURES | 0.47626 | 22812                 |
| latent16_hidden64                      | 2024 | ALL_7_FEATURES           | 0.30247 | 40596                 |
| latent16_hidden64                      | 2024 | ALL_4_SATELLITE_FEATURES | 0.45053 | 22812                 |
| latent24_hidden64                      | 2024 | ALL_7_FEATURES           | 0.27993 | 40596                 |
| latent24_hidden64                      | 2024 | ALL_4_SATELLITE_FEATURES | 0.42177 | 22812                 |
| Seasonal naive (satellite, 4 features) | 2025 | ALL_4_SATELLITE_FEATURES | 1.00511 | 22804                 |
| latent16_hidden48                      | 2025 | ALL_7_FEATURES           | 0.48619 | 40588                 |
| latent16_hidden48                      | 2025 | ALL_4_SATELLITE_FEATURES | 0.73236 | 22804                 |
| latent16_hidden64                      | 2025 | ALL_7_FEATURES           | 0.46564 | 40588                 |
| latent16_hidden64                      | 2025 | ALL_4_SATELLITE_FEATURES | 0.71454 | 22804                 |
| latent24_hidden64                      | 2025 | ALL_7_FEATURES           | 0.44008 | 40588                 |
| latent24_hidden64                      | 2025 | ALL_4_SATELLITE_FEATURES | 0.66904 | 22804                 |

## Synthetic anomaly detection

The point-anomaly protocol and gradual-growth protocol were reused from the existing evaluation scripts. A separate, explicitly defined persistent step-change test applies paired satellite-feature shifts from month 7 through month 12. Every condition was repeated with seeds 42-51. ROC-AUC is reported below as mean and sample standard deviation across replicates:

| scenario               | method            | anomaly_type | severity_sd | replicates | roc_auc_mean | roc_auc_std | anomaly_lakes_mean | untouched_lakes_mean |
| ---------------------- | ----------------- | ------------ | ----------- | ---------- | ------------ | ----------- | ------------------ | -------------------- |
| gradual_growth         | Corrected 16/48   | water_growth | 1           | 10         | 0.6108       | 0.0816      | 16.6000            | 445.0000             |
| gradual_growth         | Corrected 16/48   | water_growth | 2           | 10         | 0.8080       | 0.0663      | 16.1000            | 445.0000             |
| gradual_growth         | Corrected 16/48   | water_growth | 3           | 10         | 0.9459       | 0.0143      | 16.3000            | 445.0000             |
| gradual_growth         | Corrected 16/64   | water_growth | 1           | 10         | 0.5617       | 0.0780      | 16.6000            | 445.0000             |
| gradual_growth         | Corrected 16/64   | water_growth | 2           | 10         | 0.7521       | 0.0734      | 16.1000            | 445.0000             |
| gradual_growth         | Corrected 16/64   | water_growth | 3           | 10         | 0.9303       | 0.0152      | 16.3000            | 445.0000             |
| gradual_growth         | Corrected 24/64   | water_growth | 1           | 10         | 0.5204       | 0.0806      | 16.6000            | 445.0000             |
| gradual_growth         | Corrected 24/64   | water_growth | 2           | 10         | 0.6116       | 0.0864      | 16.1000            | 445.0000             |
| gradual_growth         | Corrected 24/64   | water_growth | 3           | 10         | 0.8202       | 0.0334      | 16.3000            | 445.0000             |
| gradual_growth         | Seasonal baseline | water_growth | 1           | 10         | 0.6286       | 0.0629      | 16.6000            | 445.0000             |
| gradual_growth         | Seasonal baseline | water_growth | 2           | 10         | 0.8738       | 0.0291      | 16.1000            | 445.0000             |
| gradual_growth         | Seasonal baseline | water_growth | 3           | 10         | 0.9744       | 0.0047      | 16.3000            | 445.0000             |
| point_anomaly          | Corrected 16/48   | vv_vh_shift  | 1           | 10         | 0.7422       | 0.0869      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | vv_vh_shift  | 2           | 10         | 0.9276       | 0.0674      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | vv_vh_shift  | 3           | 10         | 0.9882       | 0.0051      | 5.3000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | water_drop   | 1           | 10         | 0.7886       | 0.0820      | 5.4000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | water_drop   | 2           | 10         | 0.9444       | 0.0399      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | water_drop   | 3           | 10         | 0.9874       | 0.0060      | 5.6000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | water_jump   | 1           | 10         | 0.6688       | 0.0705      | 5.7000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | water_jump   | 2           | 10         | 0.9388       | 0.0393      | 5.1000             | 445.0000             |
| point_anomaly          | Corrected 16/48   | water_jump   | 3           | 10         | 0.9769       | 0.0333      | 5.4000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | vv_vh_shift  | 1           | 10         | 0.7196       | 0.0875      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | vv_vh_shift  | 2           | 10         | 0.9320       | 0.0555      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | vv_vh_shift  | 3           | 10         | 0.9857       | 0.0092      | 5.3000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | water_drop   | 1           | 10         | 0.7921       | 0.0843      | 5.4000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | water_drop   | 2           | 10         | 0.9534       | 0.0328      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | water_drop   | 3           | 10         | 0.9857       | 0.0116      | 5.6000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | water_jump   | 1           | 10         | 0.7117       | 0.0595      | 5.7000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | water_jump   | 2           | 10         | 0.9344       | 0.0408      | 5.1000             | 445.0000             |
| point_anomaly          | Corrected 16/64   | water_jump   | 3           | 10         | 0.9832       | 0.0144      | 5.4000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | vv_vh_shift  | 1           | 10         | 0.7267       | 0.0864      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | vv_vh_shift  | 2           | 10         | 0.9202       | 0.0494      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | vv_vh_shift  | 3           | 10         | 0.9853       | 0.0099      | 5.3000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | water_drop   | 1           | 10         | 0.7908       | 0.0623      | 5.4000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | water_drop   | 2           | 10         | 0.9361       | 0.0418      | 5.5000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | water_drop   | 3           | 10         | 0.9850       | 0.0084      | 5.6000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | water_jump   | 1           | 10         | 0.7179       | 0.0544      | 5.7000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | water_jump   | 2           | 10         | 0.9290       | 0.0456      | 5.1000             | 445.0000             |
| point_anomaly          | Corrected 24/64   | water_jump   | 3           | 10         | 0.9814       | 0.0193      | 5.4000             | 445.0000             |
| point_anomaly          | Seasonal baseline | vv_vh_shift  | 1           | 10         | 0.7106       | 0.0755      | 5.5000             | 445.0000             |
| point_anomaly          | Seasonal baseline | vv_vh_shift  | 2           | 10         | 0.9418       | 0.0304      | 5.5000             | 445.0000             |
| point_anomaly          | Seasonal baseline | vv_vh_shift  | 3           | 10         | 0.9851       | 0.0103      | 5.3000             | 445.0000             |
| point_anomaly          | Seasonal baseline | water_drop   | 1           | 10         | 0.7749       | 0.0738      | 5.4000             | 445.0000             |
| point_anomaly          | Seasonal baseline | water_drop   | 2           | 10         | 0.9443       | 0.0450      | 5.5000             | 445.0000             |
| point_anomaly          | Seasonal baseline | water_drop   | 3           | 10         | 0.9854       | 0.0097      | 5.6000             | 445.0000             |
| point_anomaly          | Seasonal baseline | water_jump   | 1           | 10         | 0.6599       | 0.0755      | 5.7000             | 445.0000             |
| point_anomaly          | Seasonal baseline | water_jump   | 2           | 10         | 0.9410       | 0.0260      | 5.1000             | 445.0000             |
| point_anomaly          | Seasonal baseline | water_jump   | 3           | 10         | 0.9839       | 0.0089      | 5.4000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | vv_vh_shift  | 1           | 10         | 0.8166       | 0.0749      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | vv_vh_shift  | 2           | 10         | 0.9743       | 0.0119      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | vv_vh_shift  | 3           | 10         | 0.9988       | 0.0012      | 5.3000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | water_drop   | 1           | 10         | 0.8112       | 0.0370      | 5.4000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | water_drop   | 2           | 10         | 0.9768       | 0.0074      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | water_drop   | 3           | 10         | 0.9995       | 0.0007      | 5.6000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | water_jump   | 1           | 10         | 0.7991       | 0.0563      | 5.7000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | water_jump   | 2           | 10         | 0.9721       | 0.0086      | 5.1000             | 445.0000             |
| sudden_persistent_step | Corrected 16/48   | water_jump   | 3           | 10         | 0.9994       | 0.0007      | 5.4000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | vv_vh_shift  | 1           | 10         | 0.8061       | 0.0684      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | vv_vh_shift  | 2           | 10         | 0.9783       | 0.0111      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | vv_vh_shift  | 3           | 10         | 0.9995       | 0.0006      | 5.3000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | water_drop   | 1           | 10         | 0.8505       | 0.0271      | 5.4000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | water_drop   | 2           | 10         | 0.9861       | 0.0045      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | water_drop   | 3           | 10         | 0.9998       | 0.0002      | 5.6000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | water_jump   | 1           | 10         | 0.7476       | 0.0784      | 5.7000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | water_jump   | 2           | 10         | 0.9646       | 0.0125      | 5.1000             | 445.0000             |
| sudden_persistent_step | Corrected 16/64   | water_jump   | 3           | 10         | 0.9987       | 0.0008      | 5.4000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | vv_vh_shift  | 1           | 10         | 0.7946       | 0.0700      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | vv_vh_shift  | 2           | 10         | 0.9690       | 0.0094      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | vv_vh_shift  | 3           | 10         | 0.9991       | 0.0005      | 5.3000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | water_drop   | 1           | 10         | 0.7136       | 0.0583      | 5.4000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | water_drop   | 2           | 10         | 0.9500       | 0.0186      | 5.5000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | water_drop   | 3           | 10         | 0.9975       | 0.0012      | 5.6000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | water_jump   | 1           | 10         | 0.6732       | 0.0958      | 5.7000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | water_jump   | 2           | 10         | 0.9006       | 0.0304      | 5.1000             | 445.0000             |
| sudden_persistent_step | Corrected 24/64   | water_jump   | 3           | 10         | 0.9919       | 0.0034      | 5.4000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | vv_vh_shift  | 1           | 10         | 0.8715       | 0.0517      | 5.5000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | vv_vh_shift  | 2           | 10         | 0.9908       | 0.0065      | 5.5000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | vv_vh_shift  | 3           | 10         | 1.0000       | 0.0000      | 5.3000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | water_drop   | 1           | 10         | 0.8913       | 0.0089      | 5.4000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | water_drop   | 2           | 10         | 0.9936       | 0.0030      | 5.5000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | water_drop   | 3           | 10         | 1.0000       | 0.0000      | 5.6000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | water_jump   | 1           | 10         | 0.8162       | 0.0386      | 5.7000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | water_jump   | 2           | 10         | 0.9824       | 0.0089      | 5.1000             | 445.0000             |
| sudden_persistent_step | Seasonal baseline | water_jump   | 3           | 10         | 1.0000       | 0.0000      | 5.4000             | 445.0000             |

All synthetic scenarios use 2023 validation data, which also informed early stopping/checkpoint selection. They are exploratory and not independent evidence. The persistent step-change scenario is a new in-memory extension; it is not an existing benchmark. The gradual-growth benchmark injects a six-month linear ramp into NDWI and water area. No real GLOF labels are present, and anomaly scores are not confirmed hazard labels.

Exploratory legacy comparison (same 2023 synthetic period, but old unsanitized training and different training settings): 16/48 gradual mean across severities changed from 0.7833 +/- 0.0403 to 0.7883 +/- 0.0460, where the SD is across 10 seed-level means. Existing seasonal baseline remains 0.8256 on gradual growth; corrected 16/48 is still lower. Mean point-AUC across type/severity cells was 0.8709 for legacy 16/48 and 0.8848 for corrected 16/48. These small differences are not a causal estimate of leakage correction and are not independent because 2023 informed selection.

## Selection and old checkpoint references

Selected corrected architecture: **latent16_hidden48**. The predeclared selection score was 25% point-AUC, 25% persistent-step AUC, and 50% gradual-growth AUC, averaged over anomaly types/severities; validation MSE was reported and used only as a final tie-breaker, not as the sole selector. Per-architecture synthetic means: `{"latent16_hidden48": {"gradual_auc_mean": 0.7882526253947271, "point_auc_mean": 0.8847673741156888, "selection_composite": 0.8471999706249541, "selection_rule": "0.25*point + 0.25*sudden-persistent + 0.50*gradual mean ROC-AUC; 2023 synthetic evidence is exploratory", "sudden_auc_mean": 0.9275272575946735}, "latent16_hidden64": {"gradual_auc_mean": 0.7480533279479081, "point_auc_mean": 0.8886500208073242, "selection_composite": 0.8276107255636336, "selection_rule": "0.25*point + 0.25*sudden-persistent + 0.50*gradual mean ROC-AUC; 2023 synthetic evidence is exploratory", "sudden_auc_mean": 0.9256862255513939}, "latent24_hidden64": {"gradual_auc_mean": 0.6507244987882793, "point_auc_mean": 0.8858243861839368, "selection_composite": 0.7687503059900613, "selection_rule": "0.25*point + 0.25*sudden-persistent + 0.50*gradual mean ROC-AUC; 2023 synthetic evidence is exploratory", "sudden_auc_mean": 0.8877278401997503}}`.

The best original checkpoint when reevaluated on sanitized validation inputs is shown below. It was trained on unsanitized interpolated inputs, so this is only an exploratory reference and is not a directly equivalent experiment:

| checkpoint_label | validation_mse_7_features | validation_mse_satellite_4_features |
| ---------------- | ------------------------- | ----------------------------------- |
| LSTM 24/64       | 0.17184                   | 0.23878                             |

For the old 24/64 checkpoint, changing only its 2023 inputs from interpolated to sanitized changed 7-feature MSE from 0.171338 to 0.171838 (delta +0.000500). That small inference-only delta does not isolate what retraining on sanitized inputs does.

The selected corrected architecture has 7-feature validation MSE 0.301347; the best reconstruction-only architecture is latent24_hidden64 at 0.279364. The legacy 24/64 checkpoint scored 0.171838 on sanitized inputs, versus 0.279364 for the corrected retrain. Because the legacy training settings differ (including dropout and learning rate), this gap cannot be attributed to leakage correction alone.

## Four-feature anomaly-score comparison

The selected model scores each lake-month using the four satellite features only. A single non-overlapping calendar-year 12-month window per lake-year yields at most one score per `GL_ID + date`; masked features are excluded from that month's mean. The AE encodes the full year before reconstruction, so scores are **retrospective**, not causal or real-time forecasts.

The seasonal and LSTM score rows were joined by lake and calendar month; satellite masks were checked equal. The score ranks shown in figures are empirical percentiles against each method's 2019-2022 reference-score distribution. No 2024-2025 threshold was calibrated. The LSTM reference values are in-sample training reconstructions, so their percentile scale may be optimistic and is descriptive only.

Common scored lake-months: **41,496**. Rank agreement and top-tail overlap:

| period            | common_lake_months | spearman_rho_raw_scores | spearman_p_value | top_5_percent_count | top_5_percent_overlap | top_5_percent_jaccard | top_10_percent_count | top_10_percent_overlap | top_10_percent_jaccard |
| ----------------- | ------------------ | ----------------------- | ---------------- | ------------------- | --------------------- | --------------------- | -------------------- | ---------------------- | ---------------------- |
| all_common_months | 41496              | 0.5376                  | 0.0000           | 2075                | 1303                  | 0.4577                | 4150                 | 2397                   | 0.4061                 |
| year_2019         | 5928               | 0.5601                  | 0.0000           | 297                 | 165                   | 0.3846                | 593                  | 325                    | 0.3775                 |
| year_2020         | 5928               | 0.5368                  | 0.0000           | 297                 | 172                   | 0.4076                | 593                  | 343                    | 0.4069                 |
| year_2021         | 5928               | 0.4765                  | 0.0000           | 297                 | 165                   | 0.3846                | 593                  | 303                    | 0.3431                 |
| year_2022         | 5928               | 0.4313                  | 0.0000           | 297                 | 171                   | 0.4043                | 593                  | 305                    | 0.3462                 |
| year_2023         | 5928               | 0.6003                  | 0.0000           | 297                 | 181                   | 0.4383                | 593                  | 339                    | 0.4002                 |
| year_2024         | 5928               | 0.5864                  | 0.0000           | 297                 | 175                   | 0.4177                | 593                  | 327                    | 0.3807                 |
| year_2025         | 5928               | 0.6200                  | 0.0000           | 297                 | 232                   | 0.6409                | 593                  | 446                    | 0.6027                 |

The outputs include separate score columns and availability flags. Raw score magnitudes are not compared as though their scales were equivalent.

## Limitations and defence-ready interpretation

- Correcting satellite input leakage changes the training input distribution; corrected checkpoints are new experiments, not direct substitutes for the old checkpoints.
- Only one training seed was used for model fitting as requested. Synthetic variability across seeds reflects scenario assignment, not training-seed stability.
- 2023 was used for early stopping and synthetic evaluation, so synthetic AUC has selection bias. A truly independent labelled anomaly benchmark is unavailable.
- Seasonal fallback rows use lake-level observed means where a month-specific training reference is absent. Counts are recorded above.
- The inventory has basin/sub-basin fields but no explicit lake-name field for the selected IDs; representative plots are labeled by `GL_ID`, not by unverified Imja/Tilicho/Thulagi aliases.
- Reconstruction errors can indicate unusual observations relative to model fit, but do not establish a GLOF event or hazard.

**Defensible conclusions:** (1) missing satellite inputs were reset to the standardized sentinel before model inference/training and masks remained unchanged; (2) the corrected architectures can be compared on identical observed 2023 targets, and the four-feature seasonal baseline is a matched reference; (3) synthetic comparisons are preliminary because 2023 informed model selection and no labelled independent event set was used.
