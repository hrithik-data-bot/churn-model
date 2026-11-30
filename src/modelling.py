"""modelling and ML Flow Server"""

from typing import Any
from altair import RadialGradient
import mlflow
from mlflow.models import (infer_signature, validate_serving_input,
                           convert_input_example_to_serving_input)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

from src.dump import load_data_from_mongodb

# Reading Data from Mongo DB
data = load_data_from_mongodb(database_name="churn_database",
                              collection_name="customer_churn")

# Data Preprocessing
columns = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance',
           'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited']
data = data[columns]

gender_dummies = pd.get_dummies(data=data['Gender'])
geog_dummies = pd.get_dummies(data=data['Geography'])

data = pd.concat([data, gender_dummies, geog_dummies], axis=1).drop(['France', 'Male', 'Geography', 'Gender'], axis=1)

X, y = data.drop('Exited', axis=1).values, data['Exited'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=52, stratify=y)
scaler = StandardScaler()
X_train_scaled, X_test_scaled = scaler.fit_transform(X_train), scaler.transform(X_test)

# Model Training and ML FLow server
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment(experiment_name="Churn Modelling")


with mlflow.start_run():

    model = RandomForestClassifier()

    def model_run(model: Any, X_train: Any, X_test: Any,
                  y_train: Any, y_test: Any) -> None:
        """model and ML Flow run"""

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        signature = infer_signature(X_train, model.predict(X_train))

        accuracy, precision = accuracy_score(y_pred=y_pred, y_true=y_test), precision_score(y_pred=y_pred, y_true=y_test)
        recall, f1 = recall_score(y_pred=y_pred, y_true=y_test), f1_score(y_pred=y_pred, y_true=y_test)
        cm = confusion_matrix(y_pred=y_pred, y_true=y_test)

        mlflow.log_params(model.get_params())
        mlflow.log_metric('Accuracy', float(accuracy))
        mlflow.log_metric('Precision', float(precision))
        mlflow.log_metric('Recall', float(recall))
        mlflow.log_metric('F1', float(f1))
        mlflow.set_tags({"Model": type(model).__name__, "Domain": "Insurance", "ML Model": "Classification"})
        mlflow.log_dict({"confusion_matrix": cm.tolist(), "labels": ["No Churn", "Churn"]}, "confusion_matrix.json")

        model_info = mlflow.sklearn.log_model(sk_model=model, artifact_path="model", signature=signature,
                                              skops_trusted_types=['sklearn.tree._tree.Tree'],
                                              input_example=X_train, registered_model_name=type(model).__name__)

        validate_serving_input(model_uri=model_info.model_uri,
                               serving_input=convert_input_example_to_serving_input(X_train))

    model_run(model, X_train, X_test, y_train, y_test)
    