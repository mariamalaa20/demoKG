import os
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# ==============================
# Load environment variables
# ==============================
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION")
HF_API_KEY = os.getenv("HF_API_KEY")

# ==============================
# Config
# ==============================
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
HF_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

TOP_K = 5
MIN_SCORE = 0.35


# ==============================
# Prompt Builder
# ==============================
def build_prompt(question, contexts):
    joined_context = "\n\n".join(contexts)

    return f"""
You are a medical information assistant specialized in drug prospectuses.

You MUST answer ONLY using the provided context below.
Do NOT use prior knowledge.
Do NOT make assumptions.
Do NOT generalize beyond what is explicitly written.

If the answer is clearly stated in the context:
- Provide a precise answer.
- Base your answer strictly on the relevant sentence(s).
- If possible, reflect the wording used in the context.

If the information is NOT explicitly mentioned in the context, respond EXACTLY with:
"Bu bilgi sağlanan belgelerde bulunmamaktadır."

Be medically cautious and avoid overgeneralization.

Answer in Turkish only.

Context:
{contexts}
git push -u origin main
Question:
{question}

Answer:
"""


# ==============================
# Hugging Face Router API
# ==============================
def generate_with_hf(prompt):
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": HF_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 300
    }

    response = requests.post(
        "https://router.huggingface.co/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=180
    )

    print("HF Status Code:", response.status_code)

    if response.status_code != 200:
        print("HF Error:", response.text)
        return "Model error occurred."

    result = response.json()
    return result["choices"][0]["message"]["content"]


# ==============================
# Main
# ==============================
def main():
    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Connecting to Qdrant...")
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=300.0
    )

    question = input("\nEnter your medical question: ").strip()

    query_vector = embedder.encode(
        "query: " + question,
        normalize_embeddings=True
    ).tolist()

    print("Retrieving relevant chunks from Qdrant...")

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=TOP_K,
        with_payload=True,
        with_vectors=False
    ).points

    if not results:
        print("No relevant information found.")
        return

    # Sort results by best score first
    results = sorted(results, key=lambda x: x.score, reverse=True)

    contexts = []
    best_chunk = None
    best_score = None
    best_payload = None

    print("\nRetrieved chunks:\n")

    for r in results:
        print("Score:", r.score)

        if r.score >= MIN_SCORE and r.payload and "text" in r.payload:
            contexts.append(r.payload["text"])

            # first valid chunk after sorting is the best one
            if best_chunk is None:
                best_chunk = r.payload["text"]
                best_score = r.score
                best_payload = r.payload

    if not contexts:
        print("\nAll retrieved chunks below threshold.")
        print("FINAL ANSWER:")
        print("Bu bilgi sağlanan belgelerde bulunmamaktadır.")
        return

    # ✅ Display best scoring chunk (primary evidence)
    print("\n" + "=" * 70)
    print("BEST MATCHED CHUNK (Primary Evidence)")
    print("Score:", best_score)

    if best_payload:
        print("Drug Name:", best_payload.get("drug_name"))
        print("Parent Doc ID:", best_payload.get("parent_doc_id"))

    print("-" * 70)
    print(best_chunk)
    print("=" * 70)

    prompt = build_prompt(question, contexts)

    print("\nGenerating answer using Hugging Face Router...")

    answer = generate_with_hf(prompt)

    print("\n" + "=" * 60)
    print("FINAL ANSWER:")
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    main()