
import os
import joblib
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ---------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------

XTRAIN_PATH = "SuperKart_project/data/Xtrain.csv"
XTEST_PATH = "SuperKart_project/data/Xtest.csv"
YTRAIN_PATH = "SuperKart_project/data/ytrain.csv"
YTEST_PATH = "SuperKart_project/data/ytest.csv"

MODEL_DIR = "SuperKart_project/deployment"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "SuperKart_model.pkl"
)


# ---------------------------------------------------------
# 2. Load train and test splits
# ---------------------------------------------------------

print("Loading train and test data...")

X_train = pd.read_csv(XTRAIN_PATH)
X_test = pd.read_csv(XTEST_PATH)

y_train = pd.read_csv(YTRAIN_PATH).squeeze()
y_test = pd.read_csv(YTEST_PATH).squeeze()

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape : {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape : {y_test.shape}")


# ---------------------------------------------------------
# 3. Define model
# ---------------------------------------------------------

model = HistGradientBoostingRegressor(
    random_state=42
)

# ---------------------------------------------------------
# 4. Define hyperparameter grid
# ---------------------------------------------------------

param_grid = {
    "max_iter": [100, 200],
    "max_leaf_nodes": [15, 31],
    "learning_rate": [0.05, 0.1],
    "min_samples_leaf": [10, 20]
}

# ---------------------------------------------------------
# 5. MLflow experiment
# ---------------------------------------------------------

mlflow.set_experiment(
    "MLOps_experiment"
)


# ---------------------------------------------------------
# 6. Hyperparameter tuning + MLflow tracking
# ---------------------------------------------------------

with mlflow.start_run():

    print("\nStarting hyperparameter tuning...")

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(
        X_train,
        y_train
    )

    best_model = grid_search.best_estimator_

    print("\nBest parameters:")
    print(grid_search.best_params_)

    best_cv_rmse = -grid_search.best_score_

    print(
        f"\nBest CV RMSE: "
        f"{best_cv_rmse:.4f}"
    )


    # -----------------------------------------------------
    # 7. Log best parameters
    # -----------------------------------------------------

    mlflow.log_params(
        grid_search.best_params_
    )

    mlflow.log_metric(
        "best_cv_rmse",
        best_cv_rmse
    )


    # -----------------------------------------------------
    # 8. Evaluate best model
    # -----------------------------------------------------

    y_pred = best_model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred
        )
    )

    r2 = r2_score(
        y_test,
        y_pred
    )


    # -----------------------------------------------------
    # 9. Log evaluation metrics to MLflow
    # -----------------------------------------------------

    mlflow.log_metric(
        "test_mae",
        mae
    )

    mlflow.log_metric(
        "test_rmse",
        rmse
    )

    mlflow.log_metric(
        "test_r2",
        r2
    )


    # -----------------------------------------------------
    # 10. Print evaluation results
    # -----------------------------------------------------

    print("\n========== Model Evaluation ==========")

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


    # -----------------------------------------------------
    # 11. Create MLflow model signature
    # -----------------------------------------------------

    input_example = X_train.head(5)

    prediction_example = best_model.predict(
        input_example
    )

    signature = infer_signature(
        input_example,
        prediction_example
    )


# -----------------------------------------------------
# 12. Save best model locally
# -----------------------------------------------------

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    best_model,
    MODEL_PATH
)

print(f"\nBest model saved successfully: {MODEL_PATH}")


# -----------------------------------------------------
# 13. Log best model to MLflow
# -----------------------------------------------------

try:

    mlflow.sklearn.log_model(
        sk_model=best_model,
        name="SuperKart_model",
        input_example=input_example,
        signature=signature,
        skops_trusted_types=[
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
        ]
    )

    print("Model successfully logged to MLflow.")

except Exception as e:

    print(f"MLflow model logging failed: {e}")
    print("Local model is already saved successfully.")
