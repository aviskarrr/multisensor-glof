# LSTM Autoencoder controlled fine-tuning

## Protocol

- Starting point: existing leakage-safe latent=16 / hidden=48 checkpoint; it was reused for seed 42, not retrained for the baseline screen.
- Fixed data and preprocessing: existing standardized features, scalers, 12-month windows, observation masks, and in-memory satellite sanitization. Missing S1/S2 inputs remain standardized zero sentinels; no data, scaler, or seasonal-baseline files were changed.
- Training: 2019-2022 (18,278 windows), validation/model selection: 2023 (494 windows). Adam, batch=256, max epochs=100, patience=10, gradient clipping=1.0, one LSTM layer.
- Loss definitions: masked MSE; masked Huber with delta=1.0 standardized units; satellite-weighted masked MSE with a fixed 2:1 satellite-to-other raw weight, normalized to mean feature weight 1. Invalid masked targets are zeroed before loss arithmetic; non-finite observed targets are rejected.
- Screening used training seed 42. Finalists (including baseline) use seeds 42, 43, and 44; synthetic assignment seeds are the same 42-51 for all runs. Reported standard deviations include scenario-assignment variability and, for finalists, training-seed variability.
- All synthetic experiments use 2023 and are exploratory: 2023 also informed early stopping and checkpoint selection. They are not independent generalization estimates and synthetic anomalies are not verified GLOF events.
- 2024-2025 were evaluated only after the final candidate had been selected and were not used to tune or rank candidates.
- The saved seed-42 baseline reproduced point/persistent-step/gradual mean AUCs of 0.8848/0.9275/0.7883, matching the prior single-seed result. The three-training-seed baseline mean is lower on gradual growth (0.7779), illustrating training-seed variation.

## Selection

Candidate ranking uses the approved composite: 25% point AUC, 25% persistent-step AUC, and 50% gradual-growth AUC. A candidate is admissible only if no scenario-family mean is more than 0.02 below the baseline and no scenario/severity mean is more than 0.05 below it. Individual scenario types and severities remain in the CSV; the composite is not used to hide deteriorations.

Selected configuration: **lr0p001_drop0p2_latent16_mse**  
Parameters: learning rate=0.001, dropout=0.2, latent=16, loss=mse, hidden=48.  
Composite=0.8425; point=0.8856; persistent-step=0.9285; gradual=0.7779.

Seasonal baseline mean AUCs: point=0.8808, persistent-step=0.9495, gradual=0.8256.

| candidate_id | learning_rate | dropout | latent_size | loss_name | point | persistent_step | gradual | composite | passes_noninferiority_guardrail | training_seed_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr0p001_drop0p2_latent16_mse | 0.0010 | 0.2000 | 16 | mse | 0.8856 | 0.9285 | 0.7779 | 0.8425 | True | 3 |
| lr0p001_drop0p2_latent16_huber | 0.0010 | 0.2000 | 16 | huber | 0.8876 | 0.9261 | 0.7740 | 0.8404 | True | 3 |

Synthetic ROC-AUC by type and severity (mean and sample SD; pooled over the finalists' training seeds and the 10 scenario seeds; seasonal baseline uses the 10 scenario seeds):

| candidate_id | scenario | anomaly_type | severity_sd | replicates | roc_auc_mean | roc_auc_std |
| --- | --- | --- | --- | --- | --- | --- |
| lr0p001_drop0p2_latent16_huber | gradual_growth | water_growth | 1 | 30 | 0.5890 | 0.0779 |
| lr0p001_drop0p2_latent16_huber | gradual_growth | water_growth | 2 | 30 | 0.7864 | 0.0735 |
| lr0p001_drop0p2_latent16_huber | gradual_growth | water_growth | 3 | 30 | 0.9465 | 0.0188 |
| lr0p001_drop0p2_latent16_mse | gradual_growth | water_growth | 1 | 30 | 0.6061 | 0.0763 |
| lr0p001_drop0p2_latent16_mse | gradual_growth | water_growth | 2 | 30 | 0.7893 | 0.0674 |
| lr0p001_drop0p2_latent16_mse | gradual_growth | water_growth | 3 | 30 | 0.9384 | 0.0179 |
| seasonal_naive | gradual_growth | water_growth | 1 | 10 | 0.6286 | 0.0629 |
| seasonal_naive | gradual_growth | water_growth | 2 | 10 | 0.8738 | 0.0291 |
| seasonal_naive | gradual_growth | water_growth | 3 | 10 | 0.9744 | 0.0047 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | vv_vh_shift | 1 | 30 | 0.7106 | 0.0893 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | water_drop | 1 | 30 | 0.8050 | 0.0741 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | water_jump | 1 | 30 | 0.7034 | 0.0609 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | vv_vh_shift | 2 | 30 | 0.9248 | 0.0565 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | water_drop | 2 | 30 | 0.9550 | 0.0278 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | water_jump | 2 | 30 | 0.9384 | 0.0427 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | vv_vh_shift | 3 | 30 | 0.9809 | 0.0171 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | water_drop | 3 | 30 | 0.9874 | 0.0071 |
| lr0p001_drop0p2_latent16_huber | point_anomaly | water_jump | 3 | 30 | 0.9829 | 0.0228 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | vv_vh_shift | 1 | 30 | 0.7230 | 0.0863 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | water_drop | 1 | 30 | 0.7939 | 0.0804 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | water_jump | 1 | 30 | 0.6890 | 0.0584 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | vv_vh_shift | 2 | 30 | 0.9238 | 0.0636 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | water_drop | 2 | 30 | 0.9510 | 0.0322 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | water_jump | 2 | 30 | 0.9379 | 0.0400 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | vv_vh_shift | 3 | 30 | 0.9817 | 0.0139 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | water_drop | 3 | 30 | 0.9886 | 0.0052 |
| lr0p001_drop0p2_latent16_mse | point_anomaly | water_jump | 3 | 30 | 0.9812 | 0.0236 |
| seasonal_naive | point_anomaly | vv_vh_shift | 1 | 10 | 0.7106 | 0.0755 |
| seasonal_naive | point_anomaly | water_drop | 1 | 10 | 0.7749 | 0.0738 |
| seasonal_naive | point_anomaly | water_jump | 1 | 10 | 0.6599 | 0.0755 |
| seasonal_naive | point_anomaly | vv_vh_shift | 2 | 10 | 0.9418 | 0.0304 |
| seasonal_naive | point_anomaly | water_drop | 2 | 10 | 0.9443 | 0.0450 |
| seasonal_naive | point_anomaly | water_jump | 2 | 10 | 0.9410 | 0.0260 |
| seasonal_naive | point_anomaly | vv_vh_shift | 3 | 10 | 0.9851 | 0.0103 |
| seasonal_naive | point_anomaly | water_drop | 3 | 10 | 0.9854 | 0.0097 |
| seasonal_naive | point_anomaly | water_jump | 3 | 10 | 0.9839 | 0.0089 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | vv_vh_shift | 1 | 30 | 0.7885 | 0.0717 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | water_drop | 1 | 30 | 0.8398 | 0.0305 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | water_jump | 1 | 30 | 0.7802 | 0.0613 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | vv_vh_shift | 2 | 30 | 0.9707 | 0.0130 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | water_drop | 2 | 30 | 0.9831 | 0.0064 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | water_jump | 2 | 30 | 0.9743 | 0.0096 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | vv_vh_shift | 3 | 30 | 0.9990 | 0.0012 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | water_drop | 3 | 30 | 0.9998 | 0.0003 |
| lr0p001_drop0p2_latent16_huber | sudden_persistent_step | water_jump | 3 | 30 | 0.9997 | 0.0004 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | vv_vh_shift | 1 | 30 | 0.8117 | 0.0696 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | water_drop | 1 | 30 | 0.8362 | 0.0369 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | water_jump | 1 | 30 | 0.7829 | 0.0643 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | vv_vh_shift | 2 | 30 | 0.9753 | 0.0091 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | water_drop | 2 | 30 | 0.9821 | 0.0082 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | water_jump | 2 | 30 | 0.9698 | 0.0109 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | vv_vh_shift | 3 | 30 | 0.9992 | 0.0008 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | water_drop | 3 | 30 | 0.9998 | 0.0005 |
| lr0p001_drop0p2_latent16_mse | sudden_persistent_step | water_jump | 3 | 30 | 0.9993 | 0.0008 |
| seasonal_naive | sudden_persistent_step | vv_vh_shift | 1 | 10 | 0.8715 | 0.0517 |
| seasonal_naive | sudden_persistent_step | water_drop | 1 | 10 | 0.8913 | 0.0089 |
| seasonal_naive | sudden_persistent_step | water_jump | 1 | 10 | 0.8162 | 0.0386 |
| seasonal_naive | sudden_persistent_step | vv_vh_shift | 2 | 10 | 0.9908 | 0.0065 |
| seasonal_naive | sudden_persistent_step | water_drop | 2 | 10 | 0.9936 | 0.0030 |
| seasonal_naive | sudden_persistent_step | water_jump | 2 | 10 | 0.9824 | 0.0089 |
| seasonal_naive | sudden_persistent_step | vv_vh_shift | 3 | 10 | 1.0000 | 0.0000 |
| seasonal_naive | sudden_persistent_step | water_drop | 3 | 10 | 1.0000 | 0.0000 |
| seasonal_naive | sudden_persistent_step | water_jump | 3 | 10 | 1.0000 | 0.0000 |

## Reconstruction and post-selection check

The 2023 reconstruction tables report observed-target seven-feature MSE and the directly comparable four-feature satellite MSE. Seasonal-naive MSE is restricted to the same four satellite features, lake-months, and masks. Validation MSE is not the model-selection objective.

| candidate_id | training_seeds | best_epoch_mean | seven_feature_validation_mse_mean | seven_feature_validation_mse_std | four_satellite_validation_mse_mean | four_satellite_validation_mse_std |
| --- | --- | --- | --- | --- | --- | --- |
| lr0p001_drop0p2_latent16_huber | 3 | 44.66667 | 0.30521 | 0.01460 | 0.44426 | 0.01415 |
| lr0p001_drop0p2_latent16_mse | 3 | 40.33333 | 0.29479 | 0.00725 | 0.42702 | 0.00545 |

MSE standard deviations shown for finalists are across their three training seeds. Training objectives differ for MSE and Huber candidates and should not be compared directly.

| model | year | feature | mse | valid_target_elements |
| --- | --- | --- | --- | --- |
| Seasonal naive (satellite, 4 features) | 2024 | ALL_4_SATELLITE_FEATURES | 0.65342 | 22812 |
| Selected fine-tuned candidate | 2024 | ALL_7_FEATURES | 0.32052 | 40596 |
| Selected fine-tuned candidate | 2024 | ALL_4_SATELLITE_FEATURES | 0.47626 | 22812 |
| Saved 16/48 baseline | 2024 | ALL_7_FEATURES | 0.32052 | 40596 |
| Saved 16/48 baseline | 2024 | ALL_4_SATELLITE_FEATURES | 0.47626 | 22812 |
| Seasonal naive (satellite, 4 features) | 2025 | ALL_4_SATELLITE_FEATURES | 1.00511 | 22804 |
| Selected fine-tuned candidate | 2025 | ALL_7_FEATURES | 0.48619 | 40588 |
| Selected fine-tuned candidate | 2025 | ALL_4_SATELLITE_FEATURES | 0.73236 | 22804 |
| Saved 16/48 baseline | 2025 | ALL_7_FEATURES | 0.48619 | 40588 |
| Saved 16/48 baseline | 2025 | ALL_4_SATELLITE_FEATURES | 0.73236 | 22804 |

The 2024-2025 table is an unlabeled reconstruction check only. It was generated after selection and is not a hyperparameter comparison. No anomaly ground truth is available.

## Limitations

- All tuning and early stopping use 2023; its synthetic AUC results are subject to selection bias.
- The synthetic point, six-month gradual ramp, and six-month persistent-step tests are controlled perturbations, not observed GLOF events.
- The final seed repeats are limited to three; these do not establish broad training stability.
- The selected LSTM reconstructs the full 12-month window and is retrospective, not a causal real-time forecast.
- High reconstruction error indicates an unusual fit relative to training data; it does not establish GLOF occurrence or hazard.
