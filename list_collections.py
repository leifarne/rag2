import os
from google.cloud import firestore

# --- Configuration from your main.py ---
PROJECT_ID = "tenor-y"
DATABASE_ID = "judas"

def list_firestore_collections():
    """
    Lists all root collections in a specified Firestore database.
    """
    try:
        # 1. Connect to Firestore
        print(f"Connecting to Firestore project '{PROJECT_ID}', database '{DATABASE_ID}'...")
        db = firestore.Client(project=PROJECT_ID, database=DATABASE_ID)

        # 2. Get all root collections
        print("\nFetching collections...")
        collections = db.collections()

        collection_ids = [collection.id for collection in collections]

        if not collection_ids:
            print("No root collections found in the database.")
        else:
            print("\nFound the following root collections:")
            for collection_id in collection_ids:
                print(f"- {collection_id}")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please ensure you have authenticated with Google Cloud CLI ('gcloud auth application-default login') and have permissions for this project.")

if __name__ == "__main__":
    list_firestore_collections()
