import os
from google import genai
from google.cloud import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure

# --- Configuration from your main.py ---
PROJECT_ID = "tenor-y"
DATABASE_ID = "judas"
COLLECTION_PATH = "rag/marianne/chunks"
CONTENT_FIELD = "text"
VECTOR_FIELD = "embedding"
EMBEDDING_MODEL = "models/embedding-001"
GENERATION_MODEL_HYDE = "gemini-2.5-flash-lite" # Model for generating hypothetical document
GENERATION_MODEL_RAG = "gemini-2.5-pro"   # Model for generating final RAG answer
SEARCH_TERM = "Marianne er advokat. Lag en oversikt over hennes utdanning." # The term to search for via vector similarity
SEARCH_LIMIT = 5           # Number of similar documents to retrieve

def list_collection_documents():
    """
    Performs a vector similarity search in a Firestore collection and lists
    the most relevant documents.
    """
    try:
        # 1. Initialize clients
        print("Initializing clients...")
        genai_client = genai.Client()
        db = firestore.Client(project=PROJECT_ID, database=DATABASE_ID)

        # 2. Generate a hypothetical document (HyDE) based on the search term
        print(f"Generating hypothetical document for: '{SEARCH_TERM}'...")
        hyde_prompt = f"Skriv et kort hypotetisk dokument som beskriver følgende: '{SEARCH_TERM}'"
        response = genai_client.models.generate_content(model=GENERATION_MODEL_HYDE, contents=hyde_prompt)
        hypothetical_document = response.text.strip()
        print("\n--- Hypothetical Document (HyDE) ---\n")
        print(hypothetical_document)
        print("-" * 70)

        # 3. Embed the hypothetical document to get a query vector
        print("\nEmbedding the hypothetical document...")
        embedding_result = genai_client.models.embed_content(model=EMBEDDING_MODEL, contents=hypothetical_document)
        query_vector = embedding_result.embeddings[0].values

        # 4. Perform vector similarity search in Firestore using the HyDE vector
        print(f"\nSearching for documents in '{COLLECTION_PATH}' similar to '{SEARCH_TERM}'...")
        collection_ref = db.collection(COLLECTION_PATH)
        search_query = collection_ref.find_nearest(
            vector_field=VECTOR_FIELD,
            query_vector=query_vector,
            limit=SEARCH_LIMIT,
            distance_measure=DistanceMeasure.COSINE,
            distance_result_field="distance",
        )
        similar_docs = search_query.get()
        
        if not similar_docs:
            print(f"No similar documents found for '{SEARCH_TERM}'.")
        else:
            print(f"\nFound the following {len(similar_docs)} most similar documents:")
            for doc in similar_docs:
                doc_data = doc.to_dict()
                distance = doc_data.get("distance")
                content_text = doc_data.get(CONTENT_FIELD, "[No text field found]")
                print(f"- ID: {doc.id}")
                print(f"  Similarity Score (Cosine Distance): {distance:.4f} (Lower is better)")
                print(f"  Text: {content_text}")
                print("-" * 70) # Separator for readability

            # 5. Prepare context from retrieved documents and generate final answer
            print("\n--- Generating Final Answer with RAG ---")
            context_texts = [doc.to_dict().get(CONTENT_FIELD, "") for doc in similar_docs]
            context = "\n".join(context_texts)
            
            final_rag_prompt = f"Based on the following context, answer the question: '{SEARCH_TERM}'\n\nContext:\n{context}\n\nAnswer:"

            print(f"\nSending prompt to {GENERATION_MODEL_RAG}...")
            final_response = genai_client.models.generate_content(model=GENERATION_MODEL_RAG, contents=final_rag_prompt)
            
            print("\n--- Final Generated Answer ---\n")
            print(final_response.text.strip())
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Please ensure you have authenticated with Google Cloud CLI ('gcloud auth application-default login') and have permissions for this project.")

if __name__ == "__main__":
    list_collection_documents()
