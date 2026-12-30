import os
import pandas as pd
import mlflow
import mlflow.xgboost

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier


def preprocess(df):
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    df.dropna(inplace=True)

    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    return df[features], df["Churn"]


def train():

    print("Loading dataset...")

    df = pd.read_csv("data/raw/churn.csv")

    X, y = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    os.makedirs("data/reference", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    X_train.to_csv(
        "data/reference/reference.csv",
        index=False
    )

    mlflow.set_experiment("customer-churn-mlops")

    with mlflow.start_run():

        params = {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "random_state": 42
        }

        model = XGBClassifier(**params)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        f1 = f1_score(y_test, predictions)
        auc = roc_auc_score(y_test, probabilities)

        mlflow.log_params(params)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", auc)

        mlflow.xgboost.log_model(
            model,
            artifact_path="model"
        )

        model.save_model("models/churn_model.json")

        print("Training completed!")
        print("F1 Score:", round(f1, 4))
        print("ROC-AUC:", round(auc, 4))


if __name__ == "__main__":
    train()