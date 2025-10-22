import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_data(filename):
    df = pd.read_csv(filename)
    df["Species"] = df["Species"].str.replace("Iris-", "")
    return df.drop("Id", axis=1)


def split_data(df):
    X = df.drop("Species", axis=1)
    y = df["Species"]
    return train_test_split(X, y, test_size=0.3, random_state=42)


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(X_train)
    x_test_scaled = scaler.transform(X_test)
    return x_train_scaled, x_test_scaled


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        random_state=42,
        min_samples_leaf=1,
        max_features="auto"
    )
    model.fit(X_train, y_train)
    return model


def train_svm(X_train, y_train):
    model = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)
    return report, cm, accuracy


def cross_validate(model, X, y, cv=5):
    scores = cross_val_score(model, X, y, cv=cv)
    return scores.mean(), scores.std()


def plot_confusion_matrix(cm, classes, filename="confusion_matrix.png"):
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(filename)
    plt.close()


def plot_feature_importance(model, feature_names, filename="feature_importance.png"):
    importances = np.abs(model.feature_importances_)
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 7))
    plt.title("Feature Importances")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(
        range(len(importances)), [feature_names[i] for i in indices], rotation=90
    )
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def save_results(report, accuracy, cv_mean, cv_std):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"classification_report_{timestamp}.txt"
    with open(filename, "w") as f:
        f.write(f"Classification Report - Generated at {timestamp}\n\n")
        f.write(report)
        f.write(f"\nTest Accuracy: {accuracy:.4f}\n")
        f.write(f"Cross-Validation Score: {cv_mean:.4f} (+/- {cv_std:.4f})")
    print(f"Classification report saved to {filename}")


def save_model(model, filename="model.pkl"):
    dump(model, filename)
    print(f"Model saved to {filename}")


def load_model(filename="model.pkl"):
    return load(filename)


def create_results_directory():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"results_{timestamp}"
    os.makedirs(dir_name, exist_ok=True)
    return dir_name


def save_metadata(metadata, filename="metadata.json"):
    with open(filename, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata saved to {filename}")


def main():
    print("Starting Iris flower classification...")
    results_dir = create_results_directory()
    df = load_data("iris.csv")
    print(f"Dataset shape: {df.shape}")
    X_train, X_test, y_train, y_test = split_data(df)
    x_train_scaled, x_test_scaled = scale_features(X_train, X_test)
    rf_model = train_random_forest(x_train_scaled, y_train)
    svm_model = train_svm(x_train_scaled, y_train)
    for name, model in [("Random Forest", rf_model), ("SVM", svm_model)]:
        print(f"\nEvaluating {name} model:")
        report, cm, accuracy = evaluate_model(model, x_test_scaled, y_test)
        cv_mean, cv_std = cross_validate(model, x_train_scaled, y_train)
        plot_confusion_matrix(
            cm,
            classes=df["Species"].unique(),
            filename=f"{results_dir}/{name.lower()}_confusion_matrix.png",
        )
        if hasattr(model, "feature_importances_"):
            plot_feature_importance(
                model,
                df.drop("Species", axis=1).columns,
                filename=f"{results_dir}/{name.lower()}_feature_importance.png",
            )
        save_results(report, accuracy, cv_mean, cv_std)
        save_model(model, filename=f"{results_dir}/{name.lower()}_model.pkl")
    metadata = {
        "date": datetime.now().isoformat(),
        "dataset": "iris.csv",
        "models": ["Random Forest", "SVM"],
        "preprocessing": ["StandardScaler"],
        "evaluation_metrics": [
            "accuracy",
            "classification_report",
            "confusion_matrix",
            "cross_validation",
        ],
    }
    save_metadata(metadata, filename=f"{results_dir}/metadata.json")
    print("Classification completed. Check the output files for results.")


if __name__ == "__main__":
    main()
