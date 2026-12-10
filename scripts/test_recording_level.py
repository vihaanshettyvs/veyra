from pathlib import Path
import numpy as np
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from scripts.live_csi_inference import parse_packet, extract_window_features

LABELS = {
    "additional_moving": "movement",
    "normal_movement": "movement",
    "trusted_entry": "movement",
    "additional_stationary": "no_movement",
    "normal_stationary": "no_movement",
    "normal_stationary_two": "no_movement",
}
FEATURES = [
    "norm_std_mean", "norm_std_median", "norm_std_p90",
    "norm_std_max", "norm_iqr_mean", "diff_abs_mean",
    "diff_rms", "diff_p90", "subcarrier_corr_mean",
    "subcarrier_corr_std", "spatial_std_fluctuation"
]

X, y, rounds, recordings = [], [], [], []

for path in sorted(Path("data/nov19_anika/raw").glob("*.log")):
    label = next((v for k,v in LABELS.items() if path.stem.startswith(k)), None)
    if label is None:
        continue
    r = int(path.stem.rsplit("_r",1)[1])
    packets = [parse_packet(x.strip()) for x in path.read_text(errors="ignore").splitlines()]
    packets = [p for p in packets if p is not None]

    for start in range(0, len(packets)-200+1, 100):
        f = extract_window_features(np.asarray(packets[start:start+200]))
        X.append([f[k] for k in FEATURES])
        y.append(label)
        rounds.append(r)
        recordings.append(path.name)

X, y = np.asarray(X), np.asarray(y)
rounds, recordings = np.asarray(rounds), np.asarray(recordings)

true_recordings, predicted_recordings = [], []

for held in sorted(set(rounds)):
    train, test = rounds != held, rounds == held
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=4,
        class_weight="balanced", random_state=42
    )
    model.fit(X[train], y[train])
    predictions = model.predict(X[test])

    for name in sorted(set(recordings[test])):
        mask = recordings[test] == name
        votes = Counter(predictions[mask])
        final_prediction = votes.most_common(1)[0][0]
        actual = y[test][mask][0]
        true_recordings.append(actual)
        predicted_recordings.append(final_prediction)
        print(f"{name}: true={actual}, predicted={final_prediction}, "
              f"windows={mask.sum()}, votes={dict(votes)}")

print("\nRECORDING-LEVEL RESULTS")
print("Confusion matrix:")
print(confusion_matrix(
    true_recordings, predicted_recordings,
    labels=["no_movement", "movement"]
))
print("Balanced accuracy:",
      f"{balanced_accuracy_score(true_recordings, predicted_recordings):.1%}")
