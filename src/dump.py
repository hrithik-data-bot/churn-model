"""Dump CSV to Mongo DB"""

import os
import pandas as pd
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv(".env")

def upload_csv_to_mongo(csv_file_path: str, database_name: str,
                        collection_name: str) -> None:
    """dumps csv to Mongo DB"""

    mongo_uri = os.getenv("MONGODB_URI")
    client = MongoClient(mongo_uri)
    db = client[database_name]
    collection = db[collection_name]

    df = pd.read_csv(csv_file_path)
    data = df.to_dict(orient='records')

    if data:
        result = collection.insert_many(data)
        print(f"Successfully inserted {len(result.inserted_ids)} records.")
    else:
        print("No data found in CSV.")

    client.close()   
if __name__ == "__main__":
    upload_csv_to_mongo(csv_file_path="data/churn2.csv",
                        database_name="churn_database",
                        collection_name="customer_churn")
