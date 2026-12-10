"""Compare fixed candidates by leaving entire house recordings out."""
from pathlib import Path
from datetime import datetime
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from scripts.live_csi_inference import parse_packet, extract_window_features

ROOT = Path("data/house_model")
FEATURES = ["norm_std_mean", "norm_std_median", "norm_std_p90", "norm_std_max",
            "norm_iqr_mean", "diff_abs_mean", "diff_rms", "diff_p90",
            "subcarrier_corr_mean", "subcarrier_corr_std", "spatial_std_fluctuation"]


def recordings():
    frames = []
    for path in sorted([*ROOT.glob("fast_calibration_120_*.csv"), *ROOT.glob("alternating_test/*.csv")]):
        frame = pd.read_csv(path)
        frame["label"] = frame.condition.map({"stationary": "stationary", "moving": "movement"})
        if frame.label.isna().any() or not frame.packet_count.eq(120).all():
            raise ValueError(f"Unexpected collection format in {path}")
        frames.append(frame.assign(group=str(path)))
    for folder in ("empty", "stationary"):
        for path in sorted((ROOT / folder).glob("*.csv")):
            samples, packets = [], []
            last = None
            for line in path.open(errors="replace"):
                amp = parse_packet(line)
                if amp is None:
                    continue
                timestamp = datetime.fromisoformat(line.partition(",")[0])
                if last and not 0 <= (timestamp-last).total_seconds() < 1:
                    packets.clear()
                last = timestamp
                packets.append(amp)
                if len(packets) == 120:
                    samples.append(extract_window_features(np.stack(packets)))
                    packets.clear()
            frames.append(pd.DataFrame(samples).assign(label="stationary", group=str(path)))
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="New development candidate path")
    args = parser.parse_args()
    data = recordings()
    x, y, groups = data[FEATURES], data.label, data.group
    candidates = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=.1)),
        "forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=42),
        "single_threshold": DecisionTreeClassifier(max_depth=1, random_state=42),
    }
    best = None
    for name, estimator in candidates.items():
        matrix = np.zeros((2, 2), dtype=int)
        for train, test in LeaveOneGroupOut().split(x, y, groups):
            fitted = clone(estimator).fit(x.iloc[train], y.iloc[train])
            matrix += confusion_matrix(y.iloc[test], fitted.predict(x.iloc[test]), labels=["stationary","movement"])
        tn, fp, fn, tp = matrix.ravel()
        recall, specificity = tp/(tp+fn), tn/(tn+fp)
        balanced = (recall+specificity)/2
        print(name, matrix.tolist(), f"recall={recall:.3f} specificity={specificity:.3f} precision={tp/max(1,tp+fp):.3f} balanced={balanced:.3f}")
        if best is None or balanced > best[0]:
            best = balanced, name, estimator
    print(data.groupby(["group","label"]).size().to_string())
    if args.save:
        model = best[2].fit(x,y)
        with args.save.open("xb") as out:
            joblib.dump(dict(model=model, features=FEATURES, window_size=120, step_size=20,
                             class_labels=list(model.classes_), model_type="house_development_"+best[1],
                             training_sources=sorted(groups.unique()), training_rows=len(data),
                             selection="leave one file out, pooled balanced accuracy",
                             preprocessing="scripts.live_csi_inference.parse_packet + extract_window_features",
                             created=datetime.now().isoformat(), independent_test="pending"),out)


if __name__ == "__main__":
    main()
