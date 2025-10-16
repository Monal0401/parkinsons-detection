# src/pipeline/training_pipeline.py
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    r2_score
)
import numpy as np


def run_training_pipeline():
    # Ensure reports and artifacts directories exist
    plots_dir = os.path.join("reports", "plots")
    metrics_dir = os.path.join("reports", "metrics")
    models_dir = os.path.join("artifacts", "models")

    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # Step 1: Data Ingestion
    ingestor = DataIngestion()
    cls, reg = ingestor.initiate_data_ingestion()

    # Step 2: Data Transformation
    transformer = DataTransformation()

    # Classification
    X_cls_train, X_cls_test, y_cls_train, y_cls_test, cls_scaler, cls_features = transformer.transform_classification(cls)
    print("✅ Classification Data Transformation Done")

    # Regression
    X_reg_train, X_reg_test, y_reg_train, y_reg_test, reg_scaler, reg_features = transformer.transform_regression(reg)
    print("✅ Regression Data Transformation Done")

    # Step 3: Model Training
    trainer = ModelTrainer()

    # Classification training
    best_cls_model, X_cls_test, y_cls_test = trainer.train_classification(
        X_cls_train, y_cls_train, X_cls_test, y_cls_test,
        scaler=cls_scaler,
        feature_names=cls_features
    )

    # Save classification model
    cls_model_path = os.path.join(models_dir, "best_classifier_Random_Forest.joblib")
    joblib.dump(best_cls_model, cls_model_path)
    print(f"💾 Saved classification model at: {cls_model_path}")

    # Predictions & metrics for classification
    preds_cls = best_cls_model.predict(X_cls_test)
    acc = accuracy_score(y_cls_test, preds_cls)
    prec = precision_score(y_cls_test, preds_cls, average="weighted", zero_division=0)
    rec = recall_score(y_cls_test, preds_cls, average="weighted", zero_division=0)
    f1 = f1_score(y_cls_test, preds_cls, average="weighted", zero_division=0)

    # Save classification metrics
    cls_metrics = pd.DataFrame([{
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    }])
    cls_metrics_path = os.path.join(metrics_dir, "classification_metrics.csv")
    cls_metrics.to_csv(cls_metrics_path, index=False)
    print(f"💾 Saved classification metrics at: {cls_metrics_path}")

    # Plot & save confusion matrix
    cm = confusion_matrix(y_cls_test, preds_cls)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix - Classification")
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    print(f"💾 Saved confusion matrix plot at: {cm_path}")
    plt.show()

    # Regression training
    best_reg_model, X_reg_test, y_reg_test = trainer.train_regression(
        X_reg_train, y_reg_train, X_reg_test, y_reg_test,
        scaler=reg_scaler,
        feature_names=reg_features
    )

    # Save regression model
    reg_model_path = os.path.join(models_dir, "best_regressor_Random_Forest.joblib")
    joblib.dump(best_reg_model, reg_model_path)
    print(f"💾 Saved regression model at: {reg_model_path}")

    # Predictions & metrics for regression
    preds_reg = best_reg_model.predict(X_reg_test)
    rmse = np.sqrt(mean_squared_error(y_reg_test, preds_reg))
    r2 = r2_score(y_reg_test, preds_reg)

    # Save regression metrics
    reg_metrics = pd.DataFrame([{
        "RMSE": rmse,
        "R2-Score": r2
    }])
    reg_metrics_path = os.path.join(metrics_dir, "regression_metrics.csv")
    reg_metrics.to_csv(reg_metrics_path, index=False)
    print(f"💾 Saved regression metrics at: {reg_metrics_path}")

    # Plot & save regression performance
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_reg_test, y=preds_reg, alpha=0.6)
    plt.xlabel("True motor_UPDRS")
    plt.ylabel("Predicted motor_UPDRS")
    plt.title("Regression: True vs Predicted")
    plt.plot([y_reg_test.min(), y_reg_test.max()],
             [y_reg_test.min(), y_reg_test.max()],
             color="red", linestyle="--")
    reg_path = os.path.join(plots_dir, "regression_scatter.png")
    plt.savefig(reg_path, dpi=300, bbox_inches="tight")
    print(f"💾 Saved regression scatter plot at: {reg_path}")
    plt.show()


if __name__ == "__main__":
    run_training_pipeline()
