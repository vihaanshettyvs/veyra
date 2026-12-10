from pathlib import Path
from collections import deque, Counter
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
)

from live_csi_inference import parse_packet, extract_window_features

RAW_DIR = Path("data/nov19_anika/raw")

LABELS = {
    "additional_moving": "movement",
    "normal_movement": "movement",
    "trusted_entry": "movement",
    "additional_stationary": "no_movement",
    "normal_stationary": "no_movement",
    "normal_stationary_two": "no_movement",
}

FEATURES = [
    "norm_std_mean",
    "norm_std_median",
    "norm_std_p90",
    "norm_std_max",
    "norm_iqr_mean",
    "diff_abs_mean",
    "diff_rms",
    "diff_p90",
    "subcarrier_corr_mean",
    "subcarrier_corr_std",
    "spatial_std_fluctuation",
]


def recording_info(path):
    match = re.search(r"_r([123])$", path.stem)
    if not match:
        return None

    label = next(
        (value for prefix, value in LABELS.items()
         if path.stem.startswith(prefix)),
        None,
    )

    if label is None:
        return None

    return int(match.group(1)), label


def extract_recording(path, round_number, label):
    packets = deque(maxlen=25)
    since_prediction = 0
    rows = []

    with path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            if "CSI_DATA" not in line:
                continue

            amplitude = parse_packet(line.strip())
            if amplitude is None:
                continue

            packets.append(amplitude)
            since_prediction += 1

            if len(packets) < 25 or since_prediction < 12:
                continue

            since_prediction = 0

            try:
                result = extract_window_features(np.vstack(packets))
                rows.append({
                    **result,
                    "filename": path.name,
                    "round": round_number,
                    "label": label,
                })
            except (ValueError, FloatingPointError):
                continue

    return rows


def main():
    all_rows = []

    for path in sorted(RAW_DIR.glob("*.log")):
        info = recording_info(path)
        if info is None:
            continue

        round_number, label = info
        rows = extract_recording(path, round_number, label)
        all_rows.extend(rows)

        print(
            f"Loaded {path.name}: "
            f"{len(rows)} windows, label={label}"
        )

    if not all_rows:
        raise SystemExit("No labelled recordings were loaded.")

    data = pd.DataFrame(all_rows)

    print("\n===== DATASET =====")
    print("Total windows:", len(data))
    print("Rounds:", sorted(data["round"].unique()))
    print("\nWindows by round and class:")
    print(pd.crosstab(data["round"], data["label"]))

    all_true = []
    all_pred = []
    all_files = []

    for held_out_round in (1, 2, 3):
        train = data[data["round"] != held_out_round]
        test = data[data["round"] == held_out_round]

        if train.empty or test.empty:
            print(f"\nSkipping round {held_out_round}: missing data.")
            continue

        if train["label"].nunique() != 2 or test["label"].nunique() != 2:
            print(f"\nSkipping round {held_out_round}: missing a class.")
            continue

        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(train[FEATURES], train["label"])
        predictions = model.predict(test[FEATURES])

        score = balanced_accuracy_score(test["label"], predictions)

        print(f"\n===== HOLD OUT ROUND {held_out_round} =====")
        print("Training windows:", len(train))
        print("Testing windows:", len(test))
        print("Balanced accuracy:", f"{score:.1%}")
        print(classification_report(
            test["label"],
            predictions,
            labels=["no_movement", "movement"],
            zero_division=0,
        ))

        for filename, truth, prediction in zip(
            test["filename"], test["label"], predictions
        ):
            all_files.append((filename, truth, prediction))

        all_true.extend(test["label"].tolist())
        all_pred.extend(predictions.tolist())

    print("\n===== COMBINED HELD-OUT RESULTS =====")
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(
        all_true,
        all_pred,
        labels=["no_movement", "movement"],
    ))
    print(classification_report(
        all_true,
        all_pred,
        labels=["no_movement", "movement"],
        zero_division=0,
    ))
    print(
        "Overall balanced accuracy:",
        f"{balanced_accuracy_score(all_true, all_pred):.1%}",
    )

    print("\n===== PER-RECORDING HELD-OUT RESULTS =====")
    for filename, truth, prediction in all_files:
        print(
            f"{filename}: "
            f"true={truth}, predicted={prediction}"
        )

    print("\nEvaluation complete. No model files were changed.")


if __name__ == "__main__":
    main()
