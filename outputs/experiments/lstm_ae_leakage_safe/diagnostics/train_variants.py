"""Train one-factor diagnostic variants without touching prior artifacts.

The 2023 validation split is used only for early stopping. These exploratory
results are not independent estimates of generalization.
"""

from __future__ import annotations

from pathlib import Path
import json
import random
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DIAGNOSTICS_DIR = Path(__file__).resolve().parent
RUN_DIR = DIAGNOSTICS_DIR / "procedure_matched"
EXPERIMENT_DIR = DIAGNOSTICS_DIR.parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
SOURCE_DIR = PROJECT_ROOT / "src" / "anomaly_detection"
for directory in (EXPERIMENT_DIR, SOURCE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import diagnose_gap as diagnostic
import run_experiment as experiment
import synthetic_anomaly_test as point_protocol
import synthetic_growth_test as growth_protocol


SEEDS_H6 = (42, 43, 44)
SEEDS_SINGLE = (42,)
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 256
LR = 0.001
DROP = 0.2
CLIP = 1.0
CONFIGS = [
    {"hypothesis": "H6", "name": "satellite_only", "input_mode": "satellite_only",
     "output_size": 4, "latent": 16, "hidden": 48, "seed": seed,
     "random_mask": False, "filtered": False}
    for seed in SEEDS_H6
] + [
    {"hypothesis": "H6", "name": "climate_input_satellite_targets", "input_mode": "all",
     "output_size": 4, "latent": 16, "hidden": 48, "seed": seed,
     "random_mask": False, "filtered": False}
    for seed in SEEDS_H6
] + [
    {"hypothesis": "H7", "name": f"latent{latent}", "input_mode": "all",
     "output_size": 7, "latent": latent, "hidden": 48, "seed": 42,
     "random_mask": False, "filtered": False}
    for latent in (4, 8, 16, 24)
] + [
    {"hypothesis": "H9", "name": "seasonal_top5pct_removed", "input_mode": "all",
     "output_size": 7, "latent": 16, "hidden": 48, "seed": 42,
     "random_mask": False, "filtered": True}
] + [
    {"hypothesis": "H10", "name": "random_month_masked_training", "input_mode": "all",
     "output_size": 7, "latent": 16, "hidden": 48, "seed": 42,
     "random_mask": True, "filtered": False}
]


class DiagnosticAutoencoder(nn.Module):
    def __init__(self, input_size, output_size, latent_size, hidden_size):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=1,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_size, latent_size)
        self.latent_dropout = nn.Dropout(p=DROP)
        self.decoder = nn.LSTM(
            input_size=latent_size, hidden_size=hidden_size, num_layers=1,
            batch_first=True,
        )
        self.to_features = nn.Linear(hidden_size, output_size)

    def forward(self, inputs):
        _, (hidden, _) = self.encoder(inputs)
        latent = self.latent_dropout(self.to_latent(hidden[-1]))
        decoded, _ = self.decoder(latent.unsqueeze(1).expand(-1, inputs.size(1), -1))
        return self.to_features(decoded)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def adapt_inputs(inputs, config):
    if config["input_mode"] == "satellite_only":
        return np.concatenate([inputs[..., :4], inputs[..., 7:9]], axis=-1).astype(np.float32)
    return inputs.astype(np.float32, copy=False)


def prepare_targets(targets, masks, config):
    output_size = int(config["output_size"])
    return targets[..., :output_size].astype(np.float32), masks[..., :output_size].astype(np.float32)


def random_month_mask(inputs, seed):
    masked = inputs.copy()
    rng = np.random.default_rng(seed)
    month_indices = rng.integers(0, masked.shape[1], size=len(masked))
    for index, month in enumerate(month_indices):
        masked[index, month, :4] = 0.0
        masked[index, month, 7:9] = 0.0
    return masked


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_count = 0.0, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for x, y, mask in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = experiment.masked_mse_loss(prediction, y, mask)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
            count = int(mask.sum().item())
            total_loss += float(loss.item()) * count
            total_count += count
    if total_count == 0:
        raise ValueError("Empty target mask during diagnostic training/evaluation.")
    return total_loss / total_count


def train_candidate(config, train_arrays, val_arrays):
    seed = int(config["seed"])
    set_seed(seed)
    input_size = train_arrays[0].shape[-1]
    model = DiagnosticAutoencoder(
        input_size=input_size,
        output_size=int(config["output_size"]),
        latent_size=int(config["latent"]),
        hidden_size=int(config["hidden"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    val_loader = DataLoader(
        TensorDataset(*(torch.from_numpy(a) for a in val_arrays)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    generator = torch.Generator().manual_seed(seed)
    train_dataset = TensorDataset(*(torch.from_numpy(a) for a in train_arrays))
    train_loader = None
    if not config["random_mask"]:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
        )
    history, best_state, best_loss, best_epoch = [], None, float("inf"), 0
    train_x, train_y, train_mask = train_arrays
    no_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_x = (
            random_month_mask(train_x, seed * 1000 + epoch)
            if config["random_mask"]
            else train_x
        )
        if config["random_mask"]:
            train_loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(epoch_x),
                    torch.from_numpy(train_y),
                    torch.from_numpy(train_mask),
                ),
                batch_size=BATCH_SIZE,
                shuffle=True,
                generator=generator,
            )
        if train_loader is None:
            raise RuntimeError("Training loader was not initialized.")
        train_loss = run_epoch(model, train_loader, optimizer)
        validation_loss = run_epoch(model, val_loader)
        history.append(
            {
                **config,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_loss = validation_loss
            best_epoch = epoch
            no_improvement = 0
        else:
            no_improvement += 1
        if no_improvement >= PATIENCE:
            break
    if best_state is None:
        raise RuntimeError(f"No selected checkpoint for {config}.")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    metadata = {
        **config,
        "sequence_length": 12,
        "dropout": DROP,
        "learning_rate": LR,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "gradient_clip_norm": CLIP,
        "best_epoch": best_epoch,
        "best_train_loss": history[best_epoch - 1]["train_loss"],
        "best_validation_loss": best_loss,
        "used_2024_2025": False,
    }
    return model, history, metadata


def predict(model, inputs):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(inputs), BATCH_SIZE):
            values.append(model(torch.from_numpy(inputs[start:start + BATCH_SIZE])).numpy())
    return np.concatenate(values, axis=0)


def seasonal_top5_window_mask(frame, windows):
    """Rank training windows by in-period leave-one-year-out seasonal error."""
    sorted_frame = frame.sort_values(["GL_ID", "_parsed_date"]).reset_index(drop=True)
    marked = []
    window_idx = 0
    for _, lake in sorted_frame.groupby("GL_ID", sort=True):
        lake = lake.sort_values("_parsed_date").reset_index(drop=True)
        feature_values = lake[experiment.FEATURES].to_numpy(dtype=np.float32)
        flags = lake[["s1_observed", "s2_observed"]].to_numpy(dtype=np.float32)
        year = lake["year"].to_numpy(dtype=int)
        month = pd.to_datetime(lake["_parsed_date"]).dt.month.to_numpy()
        masks = experiment.build_mask(flags)
        errors = np.zeros(len(lake), dtype=float)
        valid_counts = np.zeros(len(lake), dtype=int)
        for yi in (2019, 2020, 2021, 2022):
            target_rows = np.flatnonzero(year == yi)
            reference_rows = np.flatnonzero((year >= 2019) & (year <= 2022) & (year != yi))
            for feature in range(4):
                observed_ref = reference_rows[
                    masks[reference_rows, feature] == 1
                ]
                grouped = {}
                for row_index in observed_ref:
                    grouped.setdefault(month[row_index], []).append(feature_values[row_index, feature])
                for row_index in target_rows:
                    if masks[row_index, feature] != 1:
                        continue
                    reference = grouped.get(month[row_index], [])
                    if not reference:
                        reference = feature_values[
                            reference_rows[masks[reference_rows, feature] == 1], feature
                        ].tolist()
                    if not reference:
                        continue
                    errors[row_index] += (
                        feature_values[row_index, feature] - float(np.mean(reference))
                    ) ** 2
                    valid_counts[row_index] += 1
        for start in range(48 - 12 + 1):
            end = start + 12
            count = int(valid_counts[start:end].sum())
            score = (
                float(errors[start:end].sum() / count)
                if count
                else float("-inf")
            )
            marked.append((window_idx, score))
            window_idx += 1
    if window_idx != len(windows["X_train"]):
        raise ValueError("Training-window order does not match the seasonal ranking.")
    ranked = sorted(marked, key=lambda item: item[1], reverse=True)
    remove_count = int(np.ceil(0.05 * len(ranked)))
    excluded = {int(index) for index, _ in ranked[:remove_count]}
    mask = np.ones(len(ranked), dtype=bool)
    mask[list(excluded)] = False
    return mask, remove_count


def score_monthly(prediction, targets, masks, month_indices):
    return np.asarray(
        [
            diagnostic.safe_square_mean(
                prediction[i, month_indices[i]:month_indices[i] + 1, :4],
                targets[i, month_indices[i]:month_indices[i] + 1, :4],
                masks[i, month_indices[i]:month_indices[i] + 1, :4],
            )[0]
            for i in range(len(targets))
        ]
    )


def score_six_months(prediction, targets, masks):
    output = []
    for i in range(len(targets)):
        output.append(
            diagnostic.safe_square_mean(
                prediction[i:i + 1, 6:12, :4],
                targets[i:i + 1, 6:12, :4],
                masks[i:i + 1, 6:12, :4],
            )[0]
        )
    return np.asarray(output)


def make_step_assignments(replicate, masks):
    seed = experiment.SYNTHETIC_SEED + replicate
    rng = np.random.default_rng(seed)
    cases = list(point_protocol.product(point_protocol.ANOMALY_TYPES, point_protocol.SIZES_SD))
    counts = np.full(len(cases), 5, dtype=int)
    counts[rng.choice(len(cases), size=4, replace=False)] += 1
    chosen, assignments = set(), []
    pairs = {"water_jump": (0, 1), "water_drop": (0, 1), "vv_vh_shift": (2, 3)}
    for ci in rng.permutation(len(cases)):
        kind, severity = cases[ci]
        pair = pairs[kind]
        eligible = ((masks[:, 6:12, pair[0]] == 1) & (masks[:, 6:12, pair[1]] == 1)).any(axis=1)
        available = np.asarray([i for i in np.flatnonzero(eligible) if i not in chosen])
        for li in rng.choice(available, size=int(counts[ci]), replace=False):
            direction = -1 if kind == "water_drop" else 1
            if kind == "vv_vh_shift":
                direction = int(rng.choice((-1, 1)))
            assignments.append({"lake_index": int(li), "anomaly_type": kind,
                                "size_sd": int(severity), "direction": direction})
            chosen.add(int(li))
    return assignments


def step_inject(inputs, targets, masks, assignments, stds):
    x, y = inputs.copy(), targets.copy()
    pairs = {"water_jump": (0, 1), "water_drop": (0, 1), "vv_vh_shift": (2, 3)}
    for a in assignments:
        lake, pair = int(a["lake_index"]), pairs[str(a["anomaly_type"])]
        for month in range(6, 12):
            if masks[lake, month, pair[0]] != 1:
                continue
            for feature in pair:
                delta = int(a["direction"]) * int(a["size_sd"]) * stds[experiment.FEATURES[feature]]
                x[lake, month, feature] += delta
                y[lake, month, feature] += delta
    return x, y


def case_auc_rows(records, scenario, replicate, assignments, scores, lake_ids):
    all_assigned = {int(a["lake_index"]) for a in assignments}
    case_lakes = {}
    for a in assignments:
        if scenario == "gradual_growth":
            case = ("water_growth", int(a["size_sd"]))
        else:
            case = (str(a["anomaly_type"]), int(a["size_sd"]))
        case_lakes.setdefault(case, []).append(int(a["lake_index"]))
    rows = []
    for (kind, severity), positive in case_lakes.items():
        controls = [i for i in range(len(lake_ids)) if i not in all_assigned]
        included = np.asarray(positive + controls, dtype=int)
        labels = np.concatenate(
            [np.ones(len(positive), dtype=int), np.zeros(len(controls), dtype=int)]
        )
        auc = float(roc_auc_score(labels, scores[included]))
        for lake_index, label in zip(included, labels):
            rows.append(
                {
                    "scenario": scenario,
                    "replicate": replicate + 1,
                    "seed": diagnostic.SEED + replicate,
                    "anomaly_type": kind,
                    "severity_sd": severity,
                    "lake_id": lake_ids[lake_index],
                    "is_anomaly": int(label),
                    "score": float(scores[lake_index]),
                    "roc_auc": auc,
                }
            )
    records.extend(rows)


def evaluate_synthetic(model, config, windows, inputs, targets, masks, stds, lake_ids):
    results, pass_rows = [], []
    model_inputs = adapt_inputs(inputs, config)
    clean_prediction = predict(model, model_inputs)
    for replicate in range(diagnostic.REPEATS):
        rng = np.random.default_rng(point_protocol.SEED + replicate)
        assignments = point_protocol.choose_cases(rng, masks)
        months = point_protocol.select_scoring_months(rng, assignments, masks)
        injected_x, injected_y = point_protocol.inject_anomalies(
            inputs, targets, assignments, stds
        )
        prediction = predict(model, adapt_inputs(injected_x, config))
        point_scores = score_monthly(prediction, injected_y, masks, months)
        case_auc_rows(results, "point_anomaly", replicate, assignments, point_scores, lake_ids)

        growth_rng = np.random.default_rng(growth_protocol.SEED + replicate)
        growth_assignments = growth_protocol.choose_cases(growth_rng, masks)
        growth_x, growth_y = growth_protocol.inject_growth(
            inputs, targets, masks, growth_assignments, stds
        )
        growth_prediction = predict(model, adapt_inputs(growth_x, config))
        growth_scores = score_six_months(growth_prediction, growth_y, masks)
        case_auc_rows(results, "gradual_growth", replicate, growth_assignments, growth_scores, lake_ids)
        ramp = np.linspace(0.0, 1.0, len(growth_protocol.RAMP_MONTHS), dtype=np.float32)
        for assignment in growth_assignments:
            li, severity = int(assignment["lake_index"]), int(assignment["size_sd"])
            for ri, month in enumerate(growth_protocol.RAMP_MONTHS):
                if masks[li, month, 0] != 1:
                    continue
                for feature in (0, 1):
                    delta = float(ramp[ri] * severity * stds[experiment.FEATURES[feature]])
                    if delta == 0:
                        continue
                    pass_rows.append(
                        {
                            "hypothesis": config["hypothesis"],
                            "variant": config["name"],
                            "training_seed": config["seed"],
                            "scenario_seed": diagnostic.SEED + replicate,
                            "lake_id": lake_ids[li],
                            "severity_sd": severity,
                            "month": month + 1,
                            "feature": experiment.SATELLITE_FEATURES[feature],
                            "pass_through": float(
                                (growth_prediction[li, month, feature]
                                 - clean_prediction[li, month, feature]) / delta
                            ),
                        }
                    )

        step_assignments = make_step_assignments(replicate, masks)
        step_x, step_y = step_inject(inputs, targets, masks, step_assignments, stds)
        step_prediction = predict(model, adapt_inputs(step_x, config))
        step_scores = score_six_months(step_prediction, step_y, masks)
        case_auc_rows(results, "sudden_persistent_step", replicate, step_assignments, step_scores, lake_ids)

    for row in results:
        row.update(
            {
                "hypothesis": config["hypothesis"],
                "variant": config["name"],
                "training_seed": config["seed"],
                "latent_size": config["latent"],
                "input_mode": config["input_mode"],
                "random_month_masking": bool(config["random_mask"]),
                "filtered_training_windows": bool(config["filtered"]),
                "exploratory_2023": True,
            }
        )
    return results, pass_rows


def main():
    outputs = (
        "variant_training_history.csv",
        "variant_metrics.csv",
        "variant_synthetic_auc.csv",
        "variant_pass_through.csv",
        "variant_auc_summary.csv",
        "variant_configs.json",
        "variant_checkpoints",
    )
    existing = [name for name in outputs if (RUN_DIR / name).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite procedure-matched outputs: " + ", ".join(existing))
    (RUN_DIR / "variant_checkpoints").mkdir(parents=True)
    frame, windows = experiment.load_frame_and_windows()
    train_inputs, _ = experiment.sanitize_inputs(windows["X_train"])
    val_inputs, _ = experiment.sanitize_inputs(windows["X_val"])
    masks_train = windows["mask_train"]
    val_masks = windows["mask_val"]
    train_targets = windows["y_train"].copy()
    val_targets = windows["y_val"].copy()
    train_targets[masks_train == 0] = 0.0
    val_targets[val_masks == 0] = 0.0
    lake_ids = sorted(frame["GL_ID"].astype(str).unique().tolist())
    stds = point_protocol.observed_training_stds(frame)
    keep_train_windows, removed_count = seasonal_top5_window_mask(frame, windows)

    history_rows, metric_rows, auc_rows, passthrough_rows, config_rows = [], [], [], [], []
    for config in CONFIGS:
        x_train = adapt_inputs(train_inputs, config)
        x_val = adapt_inputs(val_inputs, config)
        y_train, train_mask = prepare_targets(train_targets, masks_train, config)
        y_val, val_mask = prepare_targets(val_targets, val_masks, config)
        if config["filtered"]:
            x_train = x_train[keep_train_windows]
            y_train = y_train[keep_train_windows]
            train_mask = train_mask[keep_train_windows]
        arrays_train = (x_train, y_train, train_mask)
        arrays_val = (x_val, y_val, val_mask)
        model, history, metadata = train_candidate(config, arrays_train, arrays_val)
        checkpoint_file = (
            RUN_DIR / "variant_checkpoints"
            / f"{config['hypothesis']}_{config['name']}_seed{config['seed']}.pt"
        )
        torch.save(
            {"state_dict": model.state_dict(), "metadata": metadata},
            checkpoint_file,
        )
        history_rows.extend(history)
        prediction = predict(model, x_val)
        satellite_observed = val_mask[..., :4].astype(bool)
        val_error = np.where(
            satellite_observed,
            (prediction[..., :4] - y_val[..., :4]) ** 2,
            0.0,
        )
        metric_rows.append(
            {
                **metadata,
                "checkpoint": checkpoint_file.name,
                "best_validation_loss": metadata["best_validation_loss"],
                "satellite_validation_mse": float(
                    val_error.sum() / satellite_observed.sum()
                ),
                "satellite_valid_targets": int(satellite_observed.sum()),
                "train_window_count": int(len(x_train)),
                "removed_train_windows_for_H9": removed_count if config["filtered"] else 0,
            }
        )
        config_rows.append(metadata)
        candidate_auc, candidate_pass = evaluate_synthetic(
            model, config, windows, val_inputs, val_targets, val_masks, stds, lake_ids
        )
        auc_rows.extend(candidate_auc)
        passthrough_rows.extend(candidate_pass)
        print(
            f"Finished {config['hypothesis']} {config['name']} seed={config['seed']} "
            f"at epoch {metadata['best_epoch']}.",
            flush=True,
        )

    pd.DataFrame(history_rows).to_csv(
        RUN_DIR / "variant_training_history.csv", index=False
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(RUN_DIR / "variant_metrics.csv", index=False)
    aucs = pd.DataFrame(auc_rows)
    aucs.to_csv(RUN_DIR / "variant_synthetic_auc.csv", index=False)
    pd.DataFrame(passthrough_rows).to_csv(
        RUN_DIR / "variant_pass_through.csv", index=False
    )
    (RUN_DIR / "variant_configs.json").write_text(
        json.dumps(
            {
                "training_years": [2019, 2020, 2021, 2022],
                "validation_year": 2023,
                "heldout_years_used": False,
                "seed_schedule": {"H6": list(SEEDS_H6), "other_variants": list(SEEDS_SINGLE)},
                "removed_windows_for_H9": removed_count,
                "configs": config_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    auc_summary = (
        aucs.drop_duplicates(
            [
                "hypothesis",
                "variant",
                "training_seed",
                "scenario",
                "anomaly_type",
                "severity_sd",
                "replicate",
            ]
        )
        .groupby(
            ["hypothesis", "variant", "training_seed", "scenario", "anomaly_type", "severity_sd"],
            as_index=False,
        )
        .agg(mean_auc=("roc_auc", "mean"), seed_sd=("roc_auc", "std"), scenario_replicates=("roc_auc", "count"))
    )
    auc_summary.to_csv(RUN_DIR / "variant_auc_summary.csv", index=False)
    print("Procedure-matched variant outputs saved under diagnostics/procedure_matched/.")


if __name__ == "__main__":
    main()
