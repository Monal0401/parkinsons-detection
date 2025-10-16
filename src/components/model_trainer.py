import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_squared_error, r2_score
)
from sklearn.model_selection import cross_val_score

class ModelTrainer:
    def __init__(self, feature_names_cls=None, feature_names_reg=None, save_dir="models"):
        self.feature_names_cls = feature_names_cls
        self.feature_names_reg = feature_names_reg
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.classifiers = {
            "Logistic Regression": LogisticRegression(max_iter=500),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(kernel="rbf", probability=True),
            "KNN": KNeighborsClassifier(n_neighbors=5)
        }

        self.regressors = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "SVR": SVR(kernel="rbf"),
            "KNN": KNeighborsRegressor(n_neighbors=5)
        }

    def save_model(self, obj, filename):
        """Save object (model/scaler/features) to disk."""
        path = os.path.join(self.save_dir, filename)
        joblib.dump(obj, path)
        print(f"💾 Saved: {path}")

    def train_classification(self, X_train, y_train, X_test, y_test, scaler, feature_names=None):
        print("\n🔹 Training Classification Models...\n")
        best_score, best_model = 0, None

        for name, model in self.classifiers.items():
            scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
            mean_score = np.mean(scores)
            print(f"{name} CV Accuracy: {mean_score:.4f}")

            if mean_score > best_score:
                best_score = mean_score
                best_model = (name, model)

        best_name, final_model = best_model
        final_model.fit(X_train, y_train)
        preds = final_model.predict(X_test)

        print(f"\n✅ Best Classifier: {best_name}")
        print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, preds))
        print("\nClassification Report:")
        print(classification_report(y_test, preds))

        # Save model + scaler + features
        self.save_model(final_model, f"best_classifier_{best_name.replace(' ', '_')}.joblib")
        self.save_model(scaler, "scaler_classification.joblib")
        if feature_names is not None:
            self.save_model(feature_names, "features_classification.joblib")

        return final_model, X_test, y_test

    def train_regression(self, X_train, y_train, X_test, y_test, scaler, feature_names=None):
        print("\n🔹 Training Regression Models...\n")
        best_score, best_model = -np.inf, None

        for name, model in self.regressors.items():
            scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
            mean_score = np.mean(scores)
            print(f"{name} CV R² Score: {mean_score:.4f}")

            if mean_score > best_score:
                best_score = mean_score
                best_model = (name, model)

        best_name, final_model = best_model
        final_model.fit(X_train, y_train)
        preds = final_model.predict(X_test)

        print(f"\n✅ Best Regressor: {best_name}")
        print(f"Test R² Score: {r2_score(y_test, preds):.4f}")
        print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, preds)):.4f}")

        # Save model + scaler + features
        self.save_model(final_model, f"best_regressor_{best_name.replace(' ', '_')}.joblib")
        self.save_model(scaler, "scaler_regression.joblib")
        if feature_names is not None:
            self.save_model(feature_names, "features_regression.joblib")

        return final_model, X_test, y_test
