exec(open("scripts/compare_window_models.py").read().split("for size in")[0])

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

X, y, rounds = [], [], []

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

X, y, rounds = np.asarray(X), np.asarray(y), np.asarray(rounds)

configs = [
    (100, None, 2),
    (200, None, 2),
    (300, None, 2),
    (200, 5, 2),
    (200, 10, 4),
]

for trees, depth, leaf in [(200, 10, 4)]:
    truth, pred = [], []
    for held in sorted(set(rounds)):
        tr, te = rounds != held, rounds == held
        model = RandomForestClassifier(
            n_estimators=trees, max_depth=depth,
            min_samples_leaf=leaf, class_weight="balanced",
            random_state=42
        )
        model.fit(X[tr], y[tr])
        round_pred = model.predict(X[te])
        print(f"  held-out round {held}: {balanced_accuracy_score(y[te], round_pred):.1%}")
        pred.extend(round_pred)
        truth.extend(y[te])
    score = balanced_accuracy_score(truth, pred)
    print(f"trees={trees}, depth={depth}, leaf={leaf}: {score:.1%}")

print("Existing model untouched.")
