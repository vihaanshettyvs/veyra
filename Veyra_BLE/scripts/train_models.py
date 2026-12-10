 
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("csi_features.csv")

target_col = "label_2class"

meta_cols = [
    "filename",
    "round",
    "label_4class",
    "label_3class",
    "label_2class",
]

feature_cols = [c for c in df.columns if c not in meta_cols]

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    ),

    "SVM (RBF Kernel)": make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            random_state=42,
            class_weight="balanced",
        ),
    ),
}

print("\n==========================================")
print("VEYRA: BINARY CSI MOTION DETECTION")
print("==========================================")

print(f"Total windows: {len(df)}")
print("\nClass distribution:")
print(df[target_col].value_counts().to_string())

rounds = sorted(df["round"].unique())

for model_name, model in models.items():

    y_true_all = []
    y_pred_all = []

    print(f"\n========== {model_name} ==========")

    for test_round in rounds:

        train_df = df[df["round"] != test_round]
        test_df = df[df["round"] == test_round]

        model.fit(train_df[feature_cols], train_df[target_col])

        predictions = model.predict(test_df[feature_cols])

        y_true_all.extend(test_df[target_col])
        y_pred_all.extend(predictions)

        accuracy = accuracy_score(
            test_df[target_col],
            predictions,
        )

        print(f"\nTest Round: {test_round}")
        print(f"Training windows: {len(train_df)}")
        print(f"Testing windows: {len(test_df)}")
        print(f"Round accuracy: {accuracy:.2%}")

    print("\n--- Combined Cross-Round Results ---")

    print(
        f"Cross-Round Accuracy: "
        f"{accuracy_score(y_true_all, y_pred_all):.2%}"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true_all,
            y_pred_all,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true_all,
            y_pred_all,
            labels=["no_movement", "movement"],
        )
    )

final_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
)

final_model.fit(df[feature_cols], df[target_col])

joblib.dump(
    {
        "model": final_model,
        "features": feature_cols,
        "target": target_col,
        "classes": list(final_model.classes_),
    },
    "veyra_csi_model.joblib",
)

print("\nSaved BINARY model bundle to: veyra_csi_model.joblib")

