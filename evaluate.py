import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "diabetes_model.joblib")
OUT_DIR = os.path.join(BASE_DIR, "reports")


def resolve_model_path() -> str:
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    models_dir = os.path.join(BASE_DIR, "models")
    if os.path.isdir(models_dir):
        for fname in os.listdir(models_dir):
            if fname.endswith((".joblib", ".pkl", ".sav")):
                return os.path.join(models_dir, fname)
    return MODEL_PATH


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    target_col = "Outcome" if "Outcome" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(resolve_model_path())

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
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

    estimator = model.named_steps.get("clf", model) if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        importances = pd.Series(
            estimator.feature_importances_, index=X.columns
        ).sort_values(ascending=True)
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