import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

DATA_PATH = "data/diabetes.csv"
MODEL_PATH = "models/model.pkl"
OUT_DIR = "reports"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = pd.read_csv(DATA_PATH)

    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    data[zero_cols] = data[zero_cols].replace(0, np.nan)

    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(MODEL_PATH)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("ROC Curve")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "roc_curve.png"), dpi=150)
    plt.close(fig)

    clf = model.named_steps.get("clf")
    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values()
        fig, ax = plt.subplots(figsize=(6, 4))
        importances.plot(kind="barh", ax=ax)
        ax.set_title("Feature Importance")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=150)
        plt.close(fig)

    print(f"Saved evaluation plots to {OUT_DIR}/")


if __name__ == "__main__":
    main()
