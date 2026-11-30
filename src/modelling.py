"""modelling and ML Flow Server"""

import os
import pickle
from typing import Any
from altair import RadialGradient
import mlflow
from mlflow.models import (infer_signature, validate_serving_input,
                           convert_input_example_to_serving_input)
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier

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
    
    model = RandomForestClassifier(random_state=52)

    def model_run(model: Any, X_train: Any, X_test: Any,
                  y_train: Any, y_test: Any) -> None:
        """model and ML Flow run"""
    
        param_grid = {"n_estimators": [200, 300, 500, 800, 1000],
                      "max_depth": [10, 20, 30], "min_samples_split": [2, 5, 10],
                      "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2"]}

        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring="accuracy", cv=3, n_jobs=-1, verbose=2)
        grid_search.fit(X_train, y_train)
        print("Best Parameters:", grid_search.best_params_)
        
        best_model = grid_search.best_estimator_
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)

        accuracy = accuracy_score(y_pred=y_pred, y_true=y_test)
        cm = confusion_matrix(y_pred=y_pred, y_true=y_test)

        signature = infer_signature(X_train, best_model.predict(X_train))

        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric('Accuracy', float(accuracy))
        mlflow.set_tags({"Model": type(best_model).__name__, "Domain": "Customer Churn", "ML Model": "Classification", "Tuning": "GridSearchCV"})
        mlflow.log_dict({"confusion_matrix": cm.tolist(), "labels": ["No Churn", "Churn"]}, "confusion_matrix.json")

        model_info = mlflow.sklearn.log_model(sk_model=best_model, artifact_path="model", signature=signature, 
                                              skops_trusted_types=['sklearn.tree._tree.Tree'], input_example=X_train,
                                              registered_model_name=type(model).__name__)

        validate_serving_input(model_uri=model_info.model_uri,
                               serving_input=convert_input_example_to_serving_input(X_train))
        
        os.makedirs("models", exist_ok=True)
        with open(f"models/best_tuned_{type(best_model).__name__}.pkl", 'wb') as file:
            pickle.dump(best_model, file)

    model_run(model, X_train_scaled, X_test_scaled, y_train, y_test)
