import os
import sys
from google import genai
from google.cloud import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure

# --- Firebase Functions ---
# Import the function that will be deployed.
# The `process_pdf` function from layout_parser.py is now exposed for deployment.
from layout_parser import process_pdf

# --- Configuration ---
PROJECT_ID = "tenor-y"
DATABASE_ID = "judas"
COLLECTION_PATH = "rag/marianne/chunks"
VECTOR_FIELD = "embedding" # Assumed name of the vector field in Firestore
CONTENT_FIELD = "text"     # Assumed name of the text content field in Firestore
EMBEDDING_MODEL = "models/embedding-001"
GENERATION_MODEL = "gemini-1.5-flash" # Corrected model name


def run_cli():
    """
    Performs a vector similarity search in Firestore based on a user prompt,
    then uses the results to generate content with the Gemini API.
    """
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} \"<your prompt>\"")
        sys.exit(1)

    user_prompt = " ".join(sys.argv[1:])
    print(f"User Prompt: {user_prompt}\n")

    # 1. Connect to Firestore
    client = genai.Client()
    db = firestore.Client(project=PROJECT_ID, database=DATABASE_ID)

    # 2. Embed the user prompt to get a query vector
    print("Embedding user prompt...")
    embedding_result = client.embed_content(model=EMBEDDING_MODEL, content=user_prompt, task_type="retrieval_query")
    query_vector = embedding_result.embeddings[0].values

    # 3. Perform vector similarity search in Firestore
    print(f"Searching for similar documents in '{COLLECTION_PATH}'...")
    collection_ref = db.collection(COLLECTION_PATH)
    search_query = collection_ref.find_nearest(vector_field=VECTOR_FIELD, query_vector=query_vector, limit=5, distance_measure=DistanceMeasure.COSINE, distance_result_field="distance")
    similar_docs = [doc.to_dict() for doc in search_query.get()]

    # 4. Prepare context and send to the generative model
    context = "\n".join([doc.get(CONTENT_FIELD, "") for doc in similar_docs])
    rag_prompt = f"Based on the following context, answer the question.\n\nContext:\n{context}\n\nQuestion: {user_prompt}"

    print("\nGenerating answer...")
    model = client.get_model(GENERATION_MODEL)
    response = model.generate_content(rag_prompt)
    print("\n--- Generated Answer ---\n")
    print(response.text.strip())

if __name__ == "__main__":
    run_cli()