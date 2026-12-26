# Why the LSTM scores below the seasonal baseline

## Summary

The saved comparison was reproduced exactly before further analysis. On the exploratory 2023 synthetic evaluation, the selected LSTM scores slightly higher on point anomalies, but lower on persistent steps and gradual growth; its weighted composite is 0.8472 versus 0.8704 for the seasonal baseline. The evidence supports partial reconstruction of injected changes as one mechanism, but does not show that it is the only cause. Changing inputs, latent size, high-score training-window filtering, or training-time random-month masking did not produce a defensible improvement over the seasonal comparator.

All 2023 results below are exploratory: 2023 was used for early stopping/checkpoint selection and for the synthetic evaluation. No 2024-2025 observations were used for model selection. Synthetic anomalies are controlled perturbations, not verified GLOF events.

## Reproduced headline comparison

| Method | Point | Persistent step | Gradual growth | Composite (0.25 / 0.25 / 0.50) |
| --- | ---: | ---: | ---: | ---: |
| Selected leakage-safe LSTM 16/48 | 0.8848 | 0.9275 | 0.7883 | 0.8472 |
| Seasonal baseline | 0.8808 | 0.9495 | 0.8256 | 0.8704 |

The selected checkpoint is `../checkpoints/latent16_hidden48.pt` (latent 16, hidden 48, dropout 0.2, learning rate 0.001, seed 42, best epoch 31). Its inference mode disables dropout. Inputs are the existing standardized values; scalers were fitted on 2019-2022. Satellite values with missing observation flags are zeroed in memory, observation flags and target masks are preserved, and climate/LST channels are unchanged.

Paired differences use shared synthetic cases and lake-level bootstrap resampling (1,000 replicates):

| Contrast | LSTM minus seasonal AUC | 95% lake-bootstrap interval |
| --- | ---: | ---: |
| Point | +0.0040 | [-0.0095, +0.0171] |
| Persistent step | -0.0220 | [-0.0289, -0.0156] |
| Gradual growth | -0.0373 | [-0.0507, -0.0246] |
| Weighted composite | -0.0232 | [-0.0315, -0.0152] |

The point-anomaly difference is not distinguishable from zero in this bootstrap; the step, growth, and composite intervals are below zero.

## Step 0: implementation and data checks

- The saved table reproduced to the stored precision, including all three scenario means and the weighted composite.
- The selected checkpoint metadata matches the stated 16/48 configuration. The model is in evaluation mode, so dropout is disabled.
- The model consumes the existing nine channels and reconstructs seven features; the primary anomaly score uses the four satellite features.
- The same standardized injection deltas are applied to the model input and target. Perturbations use observed 2019-2022 standardized satellite standard deviations. The point and persistent-step scenarios change NDWI plus water area for water jumps/drops, or VV plus VH for radar shifts. The six-month gradual-growth ramp changes NDWI plus water area.
- Observation masks are unchanged and invalid satellite targets are excluded from both methods' scores. The LSTM inputs are sanitized in memory; no CSV, scaler, checkpoint, or seasonal-baseline implementation was changed.
- Seasonal reference values for 2023 use 2019-2022 only. Recomputing them changed no baseline values (maximum absolute difference 0); there are three fallback instances for each of the two S2 features. The premise that this comparison used 2024-2025 seasonal references is not supported.
- Each scenario seed uses the same assigned lakes and labels for the methods. For point/growth cases, 49 lakes are injected across cases and the other 445 are controls for each case. Controls exclude all assigned anomaly lakes.

See [`step0_checks.json`](./step0_checks.json), [`table_reproduction.csv`](./table_reproduction.csv), and [`h3_reference_check.csv`](./h3_reference_check.csv) for machine-readable checks.

## Hypothesis evidence

| Hypothesis | Evidence | Change in AUC / interval | Verdict |
| --- | --- | --- | --- |
| H1: the LSTM copies injected changes | Growth pass-through is partial, not full. At 1 SD, mean pass-through is 0.364 for NDWI and 0.276 for water area; at 3 SD it is 0.284 and 0.223. The example plot deliberately shows the five lowest and five highest pass-through lakes. | Pass-through is a reconstruction ratio, not an AUC effect. | Supported as a mechanism, not a complete explanation. |
| H2: contaminated input explains some of the gap | In the oracle replay, the model reconstructs the clean input but is scored against injected targets. This is not a deployable scoring method. | Oracle minus normal-input LSTM: growth +0.0877 [0.0785, 0.0967]; point +0.0241 [0.0196, 0.0291]; step +0.0356 [0.0296, 0.0418]. | Supported as evidence that injected values in the input suppress residuals. |
| H3: seasonal baseline has more reference years | The 2023 seasonal reference reproduces using 2019-2022 only; no 2024-2025 rows enter it. | Reference-only change: 0.0000 AUC / score difference. | Not supported. |
| H4: score scaling explains the gap | Lake/feature residual-RMS scaling gives growth AUC 0.7766; calendar-month residual-RMS gives 0.7888 versus raw 0.7883. Scaling has different effects across point and step cases and does not consistently improve the composite. Calendar-month scales have at most four training-year samples per lake/month/feature, with fallbacks for sparse cells. | Growth change versus raw: -0.0117 (RMS); +0.0006 (month-RMS). | Not supported as a meaningful general fix. |
| H5: seasonal-cycle errors drive false alarms | Clean 2023 LSTM false-alarm rate peaks at 16.2% in July versus 7.3% for the seasonal baseline, using each method's 2019-2022 95th-percentile threshold. Small- versus large-lake false-alarm rates are similar for the LSTM (5.6% versus 4.9%). | No paired synthetic-AUC intervention was identified. | Inconclusive; July is a visible diagnostic issue, but causation of the synthetic gap is not established. |
| H6: extra channels hurt | Satellite-only training: point 0.8839, step 0.8965, growth 0.6949, composite 0.7925. Climate-input/satellite-target training: point 0.8878, step 0.8976, growth 0.7075, composite 0.8001. Both were trained with three model seeds; detailed mean and SD are in the variant CSVs. | Climate input versus satellite-only: growth +0.0126, composite +0.0076; both remain below the selected model. | Not supported as an explanation of the selected model's gap. |
| H7: bottleneck size is wrong | Latent 16 is best among the tested 4/8/16/24 sizes on the composite. Latent 24 lowers four-feature validation MSE to 0.3970 from 0.4292 but reduces growth AUC to 0.7077. | Latent 16 composite 0.8472; latent 4 0.8282, 8 0.8254, 24 0.8033. | Not supported; the selected latent size is preferable among these tests. |
| H8: missing data affects the LSTM more | All validation lakes fall in the 9-12 observed-month bin, with 12 observed satellite months on average. | No useful missingness-stratified contrast is estimable. | Inconclusive due to insufficient missingness variation. |
| H9: real changes in training data weaken the model | Removing the 5% highest seasonal-score training windows leaves 17,364 windows. Growth AUC is 0.7483 and composite 0.8270, below the selected checkpoint. The filter uses seasonal-baseline scores, so this is a baseline-informed diagnostic. | Growth versus selected LSTM: -0.0400; composite: -0.0202. | Not supported by this controlled run. |
| H10: masking scored months prevents copying | Without retraining, hiding the scored month improves gradual-growth AUC to 0.8151, while point and step are nearly unchanged. Training with a random hidden month per window instead gives growth 0.7570 and composite 0.8325. | Hide-month minus raw LSTM: growth +0.0269 [0.0202, 0.0335]; point +0.0016 [-0.0022, 0.0060]; step -0.0022 [-0.0057, 0.0013]; composite +0.0133 [0.0095, 0.0172]. | Supported for hiding the scored months at inference; random-month training did not help. |

The H1 and H2 figures are [`h1_pass_through_examples.png`](./h1_pass_through_examples.png) and [`h2_oracle_auc.png`](./h2_oracle_auc.png).

## Controlled retraining results

The following AUC means average over scenario replicates 42-51; SDs across replicates (and across the three training seeds for H6) are available in [`variant_scenario_summary.csv`](./procedure_matched/variant_scenario_summary.csv). Per-severity results are in [`variant_auc_by_severity.csv`](./procedure_matched/variant_auc_by_severity.csv). The H6 validation MSEs are satellite-only-target losses and are not directly comparable to seven-target MSE.

| Variant | Point AUC | Step AUC | Growth AUC | Composite | Four-feature validation MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected LSTM 16/48 | 0.8848 | 0.9275 | 0.7883 | 0.8472 | 0.4292 |
| H6 satellite-only input (3 training seeds) | 0.8839 | 0.8965 | 0.6949 | 0.7925 | 0.3251 mean |
| H6 climate input, satellite targets (3 training seeds) | 0.8878 | 0.8976 | 0.7075 | 0.8001 | 0.3231 mean |
| H7 latent 4 | 0.8649 | 0.9187 | 0.7647 | 0.8282 | 0.6559 |
| H7 latent 8 | 0.8754 | 0.9224 | 0.7519 | 0.8254 | 0.5592 |
| H7 latent 16 retraining reference | 0.8848 | 0.9275 | 0.7883 | 0.8472 | 0.4292 |
| H7 latent 24 | 0.8842 | 0.9135 | 0.7077 | 0.8033 | 0.3970 |
| H9 remove top 5% seasonal-score windows | 0.8887 | 0.9227 | 0.7483 | 0.8270 | 0.4336 |
| H10 random-month masking during training | 0.8872 | 0.9288 | 0.7570 | 0.8325 | 0.4295 |
| Seasonal baseline | 0.8808 | 0.9495 | 0.8256 | 0.8704 | - |

The H7 latent-16 rerun reproduces the selected model's reported AUCs, but it is a separate training run, not the selected checkpoint. In every tested retrained variant, growth remains below the seasonal AUC; no variant beats the seasonal composite.

The full ranking is in [`ranked_comparison.csv`](./procedure_matched/ranked_comparison.csv); configuration metadata, epoch histories, validation metrics, and per-severity AUCs are in [`variant_configs.json`](./procedure_matched/variant_configs.json), [`variant_training_history.csv`](./procedure_matched/variant_training_history.csv), [`variant_metrics.csv`](./procedure_matched/variant_metrics.csv), and [`variant_auc_by_severity.csv`](./procedure_matched/variant_auc_by_severity.csv). The lake-month-level candidate scores and hide-month bootstrap are in [`variant_scores.csv`](./procedure_matched/variant_scores.csv) and [`h10_hide_month_paired_bootstrap.csv`](./procedure_matched/h10_hide_month_paired_bootstrap.csv); checkpoints are under [`variant_checkpoints/`](./procedure_matched/variant_checkpoints/).

## How much of the growth gap is explained?

The selected LSTM's growth deficit is 0.0373 AUC (0.8256 seasonal minus 0.7883 LSTM).

- The hide-scored-month intervention adds 0.0269 AUC, numerically closing about 72% of that deficit; 0.0105 remains versus the seasonal baseline. This is a changed inference method, not a causal decomposition of the original model.
- The clean-input oracle gain is 0.0877, about 235% of the measured deficit. It is deliberately non-operational and indicates that contaminated context can suppress the anomaly residual; it cannot be interpreted as an additive share of the gap.
- These interventions overlap. Do not add their percentages. The controlled retraining variants do not supply additional evidence of a fix.

## Interpretation and limitations

1. The LSTM is an entire-window retrospective reconstructor. A changed month is visible to the model while that month is being reconstructed, so the resulting score is not a causal/real-time forecast error.
2. Hiding scored months improves gradual-growth AUC, but the model still does not beat the seasonal baseline; random-month training did not reproduce that benefit.
3. Only the H6 input comparison used three training seeds. H7, H9, and H10 retraining used one training seed each; their scenario SD does not measure training-seed variability.
4. Synthetic cases are artificial standardized perturbations, not verified real lake expansions or GLOF events. Results cannot establish operational detection performance.
5. The 2023 validation year informed checkpoint selection, so all 2023 findings are exploratory. An independent later-year or event-verified evaluation is needed before claiming generalization.
6. The first variant run, which reseeded the shuffled loader each epoch, is retained separately in [`preliminary_shuffle_variants/`](./preliminary_shuffle_variants/). It is excluded from conclusions; all retraining results above use the established persistent-loader procedure.

## Three-sentence answer for a defence panel

We reproduced the exploratory 2023 comparison: the selected LSTM was slightly better on point anomalies but worse on persistent steps and gradual growth, leaving its composite below the seasonal baseline. Hiding the scored months improved gradual-growth AUC by 0.027 (95% lake-bootstrap interval 0.020 to 0.034), while the non-operational clean-input oracle gained 0.088, so reconstruction copying is a plausible contributor but the effects overlap and are not additive. The tested retraining variants did not beat the seasonal baseline, and because 2023 informed selection and these anomalies are synthetic, the result is not yet evidence of real GLOF detection performance.

## Reproduction

From the repository root, using the project virtual environment:

```powershell
.\venv\Scripts\python.exe outputs\experiments\lstm_ae_leakage_safe\diagnostics\diagnose_gap.py
.\venv\Scripts\python.exe outputs\experiments\lstm_ae_leakage_safe\diagnostics\secondary_diagnostics.py
.\venv\Scripts\python.exe outputs\experiments\lstm_ae_leakage_safe\diagnostics\train_variants.py
.\venv\Scripts\python.exe outputs\experiments\lstm_ae_leakage_safe\diagnostics\evaluate_variants.py
```

The first two scripts reproduce the base diagnostics; the training script refuses to overwrite procedure-matched outputs, and the evaluator writes lake-level score/bootstrap outputs under `procedure_matched/`.
