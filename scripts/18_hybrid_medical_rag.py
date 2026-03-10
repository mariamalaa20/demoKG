import os
from dotenv import load_dotenv
from retriever_kg import retrieve_kg_context
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import requests

# ==============================
# Load environment variables
# ==============================

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION")

HF_API_KEY = os.getenv("HF_API_KEY")

# ==============================
# Initialize models
# ==============================

embedding_model = SentenceTransformer("intfloat/multilingual-e5-base")

qdrant = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

# ==============================
# Vector Retrieval
# ==============================

def vector_search(question, top_k=5):

    query_embedding = embedding_model.encode(question).tolist()

    search_result = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    ).points

    texts = []

    for hit in search_result:
        texts.append(hit.payload["text"])

    return texts

# ==============================
# Build Prompt
# ==============================

def build_prompt(question, vector_context, kg_context):

    vector_text = "\n".join(vector_context)

    prompt = f"""
You are a professional medical assistant.

Answer the question using the provided medical information.

Knowledge Graph Information:
{kg_context}

Medical Documents:
{vector_text}

Question:
{question}

Provide a clear answer for a patient.
"""

    return prompt

# ==============================
# LLM Call
# ==============================

def generate_answer(prompt):

    # Use OpenAI-compatible endpoint for HuggingFace
    API_URL = "https://router.huggingface.co/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 200
    }

    response = requests.post(API_URL, headers=headers, json=payload)

    result = response.json()
    
    # Debug: print the response to see what we're getting
    print(f"API Response Status: {response.status_code}")

    # Handle different response formats
    if "choices" in result:
        return result["choices"][0]["message"]["content"]
    elif "error" in result:
        return f"API Error: {result['error']}"
    else:
        return str(result)

# ==============================
# Hybrid RAG Pipeline
# ==============================

def hybrid_rag(question):

    print("\n🔎 Retrieving from Knowledge Graph...")
    kg_data = retrieve_kg_context(question)

    print("\n🔎 Retrieving from Vector Database...")
    vector_data = vector_search(question)

    prompt = build_prompt(question, vector_data, kg_data["context"])

    print("\n🤖 Generating answer...\n")

    answer = generate_answer(prompt)

    return answer

# ==============================
# Test
# ==============================

if __name__ == "__main__":

    while True:

        question = input("\nAsk a medical question (type exit to stop): ")

        if question.lower() == "exit":
            break

        result = hybrid_rag(question)

        print("\nAnswer:\n")
        print(result)