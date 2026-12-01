"""
Diabetes Risk Prediction and Early Awareness System - Milestone 1
-----------------------------------------------------------------
Dataset : UCI Early Stage Diabetes Risk Prediction (data/diabetes_data_upload.csv)
Model   : Random Forest Classifier

DISCLAIMER: This is an educational awareness project. It is NOT a medical
diagnosis tool and must not be used to make health decisions.

Folder layout (run main.py from this folder):
    project_folder/
    |-- main.py
    |-- data/
    |   |-- diabetes_data_upload.csv
    |-- models/     (created automatically)
    |-- outputs/    (created automatically)

Install libraries once (VS Code terminal):
    pip install pandas matplotlib seaborn scikit-learn joblib
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 0. SETTINGS
# ----------------------------------------------------------------------
# Paths are built from the location of this file, so they work on Windows
# no matter which folder VS Code's terminal is currently in.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "diabetes_data_upload.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42     # makes results repeatable
TEST_SIZE = 0.20      # 80:20 split
SHOW_PLOTS = True     # set to False if you only want the images saved

sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------
# 1. DATA LOADING
# ----------------------------------------------------------------------
def load_data(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Place 'diabetes_data_upload.csv' inside a folder named 'data' "
            "next to main.py."
        )
    df = pd.read_csv(path)
    print("Dataset loaded successfully.")
    print("Shape (rows, columns):", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    return df


# ----------------------------------------------------------------------
# 2. PREPROCESSING
# ----------------------------------------------------------------------
def preprocess(df):
    """
    Clean the data and convert text to numbers.

    Every step here is a fixed rule (Yes -> 1, No -> 0, ...). Nothing is
    "learned" from the data, so doing it before the split does NOT leak
    information from the test set.
    """
    df = df.copy()

    # Tidy column names: "Sudden weight loss" -> "sudden_weight_loss"
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Tidy text values: remove extra spaces and make lowercase
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().str.lower()

    print("\nMissing values per column:")
    print(df.isnull().sum().sum(), "missing value(s) in total")

    # Remove duplicate rows. This dataset contains exact duplicates; if we
    # kept them, the same patient could land in BOTH train and test sets,
    # which is a (hidden) form of data leakage.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplicate rows removed: {before - len(df)}  (remaining: {len(df)})")

    # Convert categories to numbers with fixed mappings
    df["gender"] = df["gender"].map({"male": 1, "female": 0})
    df["class"] = df["class"].map({"positive": 1, "negative": 0})
    symptom_cols = [c for c in df.columns if c not in ("age", "gender", "class")]
    for col in symptom_cols:
        df[col] = df[col].map({"yes": 1, "no": 0})

    # Safety check: any unexpected value would have become NaN
    if df.isnull().any().any():
        bad = df.columns[df.isnull().any()].tolist()
        raise ValueError(f"Unexpected values found in columns: {bad}")

    return df


# ----------------------------------------------------------------------
# 3. EXPLORATORY PLOT (class balance)
# ----------------------------------------------------------------------
def plot_class_distribution(df):
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=df["class"].map({0: "Negative", 1: "Positive"}),
                       order=["Negative", "Positive"])
    for container in ax.containers:
        ax.bar_label(container)
    plt.title("Class Distribution")
    plt.xlabel("Diabetes Risk Class")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# ----------------------------------------------------------------------
# 4. TRAIN MODEL
# ----------------------------------------------------------------------
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",   # handles slight class imbalance
    )
    model.fit(X_train, y_train)    # learns ONLY from training data
    return model


# ----------------------------------------------------------------------
# 5. EVALUATION
# ----------------------------------------------------------------------

def evaluate_model(model, X_test, y_test):

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate basic evaluation metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\n========== MODEL EVALUATION ==========")
    print("Accuracy:", round(acc, 2))
    print("Precision:", round(prec, 2))
    print("Recall:", round(rec, 2))
    print("F1 Score:", round(f1, 2))

    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(cm)

    # Calculate Specificity
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print("Specificity:", round(specificity, 2))

    # Calculate ROC-AUC
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)

    print("ROC-AUC:", round(auc, 2))

    # Plot Confusion Matrix
    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)

    if SHOW_PLOTS:
        plt.show()

    plt.close()

    # Plot ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    plt.figure(figsize=(6, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC = {auc:.2f})"
    )

    # Random classifier reference line
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)

    if SHOW_PLOTS:
        plt.show()

    plt.close()


# ----------------------------------------------------------------------
# 6. FEATURE IMPORTANCE
# ----------------------------------------------------------------------
def plot_feature_importance(model, feature_names):
    importance = (
        pd.DataFrame({"feature": feature_names,
                      "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
    )
    print("\nTop 5 important features:")
    print(importance.head(5).to_string(index=False))

    plt.figure(figsize=(8, 6))
    sns.barplot(data=importance, x="importance", y="feature", color="steelblue")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# ----------------------------------------------------------------------
# 7. SAVE MODEL
# ----------------------------------------------------------------------
def save_model(model, feature_names):
    bundle = {
        "model": model,
        "feature_names": list(feature_names),
        "label_meaning": {0: "Negative (lower risk)", 1: "Positive (higher risk)"},
    }
    model_path = MODEL_DIR / "diabetes_rf_model.joblib"
    joblib.dump(bundle, model_path)
    print(f"\nModel saved to: {model_path}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    print("Diabetes Risk Prediction and Early Awareness System")
    print("Educational awareness project - NOT a medical diagnosis tool.\n")

    # 1. Load
    raw_df = load_data(DATA_PATH)

    # 2. Preprocess
    df = preprocess(raw_df)
    plot_class_distribution(df)

    # 3. Separate features (X) and target (y)
    X = df.drop(columns=["class"])
    y = df["class"]

    # 4. Train-test split (80:20). Done BEFORE training so the test set stays
    #    completely unseen. stratify keeps the class ratio equal in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")

    # 5. Train
    model = train_model(X_train, y_train)

    # 6. Evaluate on unseen test data
    evaluate_model(model, X_test, y_test)

    # 7. Feature importance
    plot_feature_importance(model, X.columns)

    # 8. Save
    save_model(model, X.columns)

    print("\nDone. Graphs are saved in the 'outputs' folder.")
    print("Reminder: results are for awareness only, not medical advice.")


if __name__ == "__main__":
    main()