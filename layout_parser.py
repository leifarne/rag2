import os
import sys
import base64
from typing import Sequence
from firebase_functions import https_fn, options
from google import genai
from google.genai.types import EmbedContentConfig
from google.cloud import documentai, firestore

from langchain_text_splitters import RecursiveCharacterTextSplitter

options.set_global_options(region="europe-west4") # Set your preferred region
# --- Configuration ---
PROJECT_ID = "tenor-y"
DATABASE_ID = "judas"
COLLECTION_PATH = "rag/parse/chunks"
EMBEDDING_MODEL = "models/embedding-001"

# --- Document AI Configuration ---
# You must create a Layout Parser processor in your Google Cloud project
# and add its ID and location here.
# https://cloud.google.com/document-ai/docs/create-processor
DOCAI_PROCESSOR_ID = "82e0a0c2dbc7ad3f"  # <-- IMPORTANT: Replace with your Processor ID
DOCAI_LOCATION = "eu"  # e.g., 'us' or 'eu'

# --- Global Client Initialization ---
# Initialize clients once in the global scope to be reused across function invocations.
# This is a performance optimization that avoids repeated setup and authentication.
try:
    docai_client = documentai.DocumentProcessorServiceClient(
        client_options={"api_endpoint": f"{DOCAI_LOCATION}-documentai.googleapis.com"}
    )
    genai_client = genai.Client()
    db = firestore.Client(project=PROJECT_ID, database=DATABASE_ID)
except Exception as e:
    print(f"CRITICAL: Failed to initialize global clients: {e}")
    # Set clients to None to handle the failure gracefully in the function.
    docai_client, genai_client, db = None, None, None

def extract_text_from_pdf(document_layout):
    """
    Recursively extracts text from a Document AI Layout object.

    The layout object can have a nested structure of blocks. This function
    traverses through all blocks and their sub-blocks to extract all text.
    """
    def _traverse_blocks(blocks: Sequence[documentai.Layout.Block]) -> str:
        """Helper function to recursively traverse blocks."""
        text_parts = []
        for block in blocks:
            if block.text_block:
                text_parts.append(block.text_block.text)
                if block.text_block.blocks:
                    text_parts.append(_traverse_blocks(block.text_block.blocks))
        return "\n".join(filter(None, text_parts))

    return _traverse_blocks(document_layout.blocks)

def parse_pdf_and_save_chunks(pdf_content: bytes, source_filename: str):
    """
    Parses PDF content using Document AI, chunks the text, and saves the
    chunks to Firestore using efficient batch operations.
    """
    try:
        # 0. Verify that global clients are available
        if not all([docai_client, genai_client, db]):
            raise RuntimeError("One or more global clients failed to initialize.")

        # 1. Call Document AI Layout Parser
        print(f"Processing file '{source_filename}' with Document AI...")
        processor_name = f"projects/{PROJECT_ID}/locations/{DOCAI_LOCATION}/processors/{DOCAI_PROCESSOR_ID}"
        raw_document = documentai.RawDocument(content=pdf_content, mime_type="application/pdf")
        request = documentai.ProcessRequest(name=processor_name, raw_document=raw_document)
        result = docai_client.process_document(request=request)
        document = result.document

        print(f"\nSuccessfully parsed document. Found {len(document.pages)} pages.")

        # 2. Extract all text from the document
        extracted_text = extract_text_from_pdf(document.document_layout)
        print(f"Extracted {len(extracted_text)} characters of text from the document.")

        # 3. Chunk the extracted text using LangChain
        print("Chunking text...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,  # Target size of each chunk in characters
            chunk_overlap=200, # Number of characters to overlap between chunks
            length_function=len,
        )
        chunks = text_splitter.split_text(extracted_text)

        if not chunks:
            print("No text chunks were generated. Nothing to save.")
            return

        # 4. Batch embed all chunks in a single API call
        print(f"Embedding {len(chunks)} chunks in a single batch API call...")
        embedding_result = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=chunks,  # Pass the list of chunks directly
            config=EmbedContentConfig(task_type="retrieval_document", output_dimensionality=768),
            # output_dimensionality is not needed for the latest models
        )
        embeddings = [e.values for e in embedding_result.embeddings]

        # 5. Batch write all chunks and embeddings to Firestore
        print(f"Saving {len(chunks)} chunks to Firestore using a batch write...")
        batch = db.batch()
        collection_ref = db.collection(COLLECTION_PATH)
        for i, (chunk, embedding_vector) in enumerate(zip(chunks, embeddings)):
            chunk_data = {
                "text": chunk,
                "file": source_filename,
                "embedding": embedding_vector
            }
            doc_ref = collection_ref.document(f"{source_filename}-chunk-{i+1}")
            batch.set(doc_ref, chunk_data)

        batch.commit()

        print(f"\nDone. Saved {len(chunks)} chunks to Firestore.")

    except Exception as e:
        print(f"\nAn error occurred: {e}")
        # Re-raise the exception to be caught by the main callable function wrapper
        raise

@https_fn.on_call()
def process_pdf(req: https_fn.CallableRequest) -> https_fn.Response:
    """
    A callable Cloud Function to process a PDF.

    Expects 'filename' and 'pdf_bytes' (as a base64 encoded string) in the request data.
    """
    filename = req.data.get("filename")
    pdf_bytes_b64 = req.data.get("pdf_bytes")

    if not filename or not pdf_bytes_b64:
        print("Error: 'filename' or 'pdf_bytes' not provided in the request data.")
        raise https_fn.HttpsError(
            code=https_fn.FunctionsErrorCode.INVALID_ARGUMENT,
            message="The function must be called with 'filename' and 'pdf_bytes' arguments."
        )

    try:
        # Decode the base64 string to bytes
        # Client SDKs encode byte arrays as base64 strings for JSON transport.
        pdf_content = base64.b64decode(pdf_bytes_b64)
        
        # Call the processing function with the PDF content and filename
        parse_pdf_and_save_chunks(pdf_content=pdf_content, source_filename=filename)
        
        return {"status": "success", "message": f"Successfully processed and chunked '{filename}'."}
    except base64.binascii.Error as e:
        print(f"Error decoding base64 string for {filename}: {e}")
        raise https_fn.HttpsError(code=https_fn.FunctionsErrorCode.INVALID_ARGUMENT, message=f"Invalid base64 string provided.")
    except Exception as e:
        print(f"Error processing {filename}: {e}")
        raise https_fn.HttpsError(code=https_fn.FunctionsErrorCode.INTERNAL, message=f"An internal error occurred while processing the file: {e}")

if __name__ == "__main__":
    # This local execution block is for testing with a local file.
    # It reads a local file and calls the main parsing function directly.
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} \"<path_to_your_pdf.pdf>\"")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    parse_pdf_and_save_chunks(pdf_content=pdf_bytes, source_filename=os.path.basename(pdf_path))