"""modelling and ML Flow Server"""

import mlflow
from mlflow.models import (infer_signature, validate_serving_input,
                           convert_input_example_to_serving_input)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             roc_auc_score)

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
    pass    