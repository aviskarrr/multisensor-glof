# Additional figure generation report

## Selected-checkpoint gate and evaluation provenance

- Selected model: **leakage-safe LSTM autoencoder, latent=16 / hidden=48, dropout=0.2, Adam lr=0.001, masked MSE, seed=42**.
- Exact checkpoint: `outputs/experiments/lstm_ae_leakage_safe/checkpoints/latent16_hidden48.pt`.
- Checkpoint SHA-256: `a5ecab324ee328bac9c62275d8afa9bbde26687877337790732b32b6ac632921`.
- `best_config.json` and checkpoint metadata agree; best epoch=31, best validation masked MSE=0.301347263341.
- The selected model implementation is the leakage-safe encoder/decoder in `outputs/experiments/lstm_ae_leakage_safe/run_experiment.py`: 9 input channels, one-layer encoder and decoder, 16-dimensional latent vector, latent dropout, and 7 output channels.
- Before plotting, the checkpoint was loaded and its generated 41,496 score rows were compared against `outputs/experiments/lstm_ae_leakage_safe/lstm_anomaly_scores.csv`. The keys, masks, valid-feature counts, and four feature-wise squared errors matched with maximum absolute numerical tolerance 1e-7. The existing score file therefore corresponds to this selected baseline; no Huber checkpoint was substituted.
- The epoch-level history was filtered to `latent16_hidden48`; the saved minimum was epoch 31. The figure uses the actual logged masked reconstruction losses.
- Seasonal score source: `outputs/predictions/seasonal_scores.csv`; its leave-one-year-out scoring implementation is `src/anomaly_detection/seasonal_score.py`. Monthly expectations use observed 2019–2022 values by lake and calendar month; for training-reference years the target year is excluded, and for 2023–2025 all training years are used. The score is the mean squared error over available satellite features; absent observations are excluded.
- Both methods use the same 41,496 lake-month keys and the same S1/S2 observation flags. LSTM score aggregation is one 12-month calendar-year reconstruction window per lake-year and one mean valid satellite-feature error per lake-month; the score is retrospective, not a causal forecast.

## Figures and inputs

All figures were generated directly in the notebook with Matplotlib, displayed inline, styled in Times New Roman with increased font sizes, and saved as 300-DPI PNG and vector PDF, and written only to `reports/figures/additional/`.

1. **Architecture** (`lstm_selected_architecture`): selected checkpoint metadata and `LeakageSafeLSTMAutoencoder`; diagrams the actual 9-channel input, hidden=48 encoder, latent=16, dropout=0.2, repeated latent vector, hidden=48 decoder, and 7-feature output. Observation flags are distinguished from reconstruction targets.
2. **Training history** (`lstm_training_validation_loss`): selected model's saved epoch-level rows from `outputs/experiments/lstm_ae_leakage_safe/training_history.csv`; the best validation epoch is marked from the saved minimum.
3. **Synthetic injections** (`synthetic_anomaly_injection_patterns`): 2023 validation targets and the seeded point, persistent-step, and six-month linear-growth injection routines in `src/anomaly_detection/synthetic_anomaly_test.py`, `src/anomaly_detection/synthetic_growth_test.py`, and the leakage-safe runner. The plotted values are model-ready scaled units; only observed S2 target months are shown.
4. **Synthetic AUC heatmap** (`synthetic_auc_comparison`): `outputs/experiments/lstm_ae_leakage_safe/synthetic_results.csv` for the 16/48, 16/64, 24/64 architecture screen and seasonal method; a separate panel uses the 3-training-seed MSE/Huber comparison from `outputs/experiments/lstm_ae_finetuning/synthetic_results.csv`. Results are not pooled across those panels. A separate severity plot reports gradual-growth AUC at 1, 2, and 3 SD. All synthetic evaluations use 2023, which informed early stopping/selection, so they are exploratory.
5. **Spatial distribution** (`spatial_anomaly_distribution`): the 41,496 final score rows joined by `GL_ID` to `data/inventory/final_glaciers_master.csv`. Lake-level means are ranked within each method; colors are within-method percentiles rather than comparable raw magnitudes. The 2020 lake polygon layer matches 162 inventory GL_IDs; other lakes use inventory centroids. The selected seasonal case is marked by a red star.
6. **Ranking agreement** (`lstm_seasonal_ranking_agreement`): common lake-month scores and saved-method percentile ranks. Recalculated raw-score Spearman ρ=0.537624; top-5% sets contain 2,075 lake-months each, with 1,303 overlap and Jaccard=0.457675. Top sets refer to lake-months, not unique lakes.
7. **Seasonal case study** (`seasonal_top_anomalous_lake_case_study`): `GL086866E27775N`, selected by the highest fraction of valid seasonal lake-months at/above the global empirical q95=2.508151, with mean score as tie-breaker. It had 19/84 months above that descriptive threshold. Observed Sentinel-2 values, seasonal score, and independently recomputed per-feature contributions are shown; contribution components were verified to sum to the saved score within 1e-6.

### AUC summary (architecture screen; 10 scenario seeds)

| model | point_anomaly | sudden_persistent_step | gradual_growth |
| --- | --- | --- | --- |
| 16/64 (seed 42) | 0.8887 | 0.9257 | 0.7481 |
| 24/64 (seed 42) | 0.8858 | 0.8877 | 0.6507 |
| Seasonal baseline | 0.8808 | 0.9495 | 0.8256 |
| Selected 16/48 (seed 42) | 0.8848 | 0.9275 | 0.7883 |

### AUC summary (fine-tuning comparison; 3 LSTM seeds × 10 scenario seeds)

| model | point_anomaly | sudden_persistent_step | gradual_growth |
| --- | --- | --- | --- |
| 16/48 Huber (not selected) | 0.8876 | 0.9261 | 0.7740 |
| Seasonal baseline | 0.8808 | 0.9495 | 0.8256 |
| Selected 16/48 masked MSE | 0.8856 | 0.9285 | 0.7779 |

## Missing artifacts and limitations

- The polygon layer includes 2,420 Nepal lake polygons overall; only 162 match the 494 study inventory IDs. All matches use `GLAKE_ID` ↔ `GL_ID`; unmatched study lakes are shown at inventory centroids. The polygon CRS is EPSG:32644 and is transformed to EPSG:4326 for display.
- No district-boundary vector layer is available, so five district outlines/labels are not drawn. The current inventory also has no common-name field; all lake labels use GL_ID.
- The local data directory contains no satellite-image raster, so Figure 7 omits the requested image panel. No external imagery was added.
- Synthetic perturbations are evaluation scenarios, not verified historical GLOF events. Reconstruction/anomaly scores do not establish GLOF occurrence, hazard, risk, or warning.
- The LSTM reconstructs full calendar-year windows and is retrospective. It should not be described as real-time prediction.
- Figures were generated from existing checkpoints and result files only. No model was retrained and no original data, checkpoint, seasonal output, or prior figure was modified.

## Generated files

- `lstm_selected_architecture.pdf`
- `lstm_selected_architecture.png`
- `lstm_training_validation_loss.pdf`
- `lstm_training_validation_loss.png`
- `synthetic_anomaly_injection_patterns.pdf`
- `synthetic_anomaly_injection_patterns.png`
- `synthetic_auc_comparison.pdf`
- `synthetic_auc_comparison.png`
- `spatial_anomaly_distribution.pdf`
- `spatial_anomaly_distribution.png`
- `lstm_seasonal_ranking_agreement.pdf`
- `lstm_seasonal_ranking_agreement.png`
- `seasonal_top_anomalous_lake_case_study.pdf`
- `seasonal_top_anomalous_lake_case_study.png`
- `synthetic_gradual_auc_by_severity.pdf`
- `synthetic_gradual_auc_by_severity.png`
