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


def load_data_from_mongodb(database_name: str, collection_name: str) -> pd.DataFrame:
    """load data from MongoDB into a Pandas DataFrame."""

    try:
        mongo_uri = os.getenv("MONGODB_URI")
        client = MongoClient(mongo_uri)
        db = client[database_name]
        collection = db[collection_name]

        data = list(collection.find())
        df = pd.DataFrame(data)

        # Remove MongoDB's default _id column
        if "_id" in df.columns:
            df.drop(columns=["_id"], inplace=True)

        client.close()
        return df

    except Exception as e:
        print(f"Error loading data from MongoDB: {e}")
        return pd.DataFrame()
