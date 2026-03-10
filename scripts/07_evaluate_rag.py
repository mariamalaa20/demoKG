import os
import json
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "eval_questions.json")
RESULT_FILE = os.path.join(BASE_DIR, "log", "rag_eval_results.json")
# RESULT_FILE = "log/rag_eval_results.json"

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

If the information is NOT explicitly mentioned in the context, respond EXACTLY with:
"Bu bilgi sağlanan belgelerde bulunmamaktadır."

Answer in Turkish only.

Context:
{joined_context}

Question:
{question}

Answer:
"""


# ==============================
# Hugging Face Generation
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

    if response.status_code != 200:
        print("HF Error:", response.text)
        return "Model error occurred."

    result = response.json()
    return result["choices"][0]["message"]["content"]


# ==============================
# Load Questions
# ==============================
def load_questions():

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["questions"]


# ==============================
# Evaluation
# ==============================
def evaluate():

    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Connecting to Qdrant...")
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=300.0
    )

    questions = load_questions()

    results = []

    for i, item in enumerate(questions):

        q_type = item["type"]
        question = item["question"]

        print("\n===================================")
        print(f"Question {i+1}/{len(questions)}")
        print(question)

        query_vector = embedder.encode(
            "query: " + question,
            normalize_embeddings=True
        ).tolist()

        search_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=TOP_K,
            with_payload=True,
            with_vectors=False
        ).points

        retrieved_chunks = []
        contexts = []

        for r in search_results:

            chunk_data = {
                "score": r.score,
                "drug_name": r.payload.get("drug_name") if r.payload else None,
                "text": r.payload.get("text") if r.payload else None
            }

            retrieved_chunks.append(chunk_data)

            if r.score >= MIN_SCORE and r.payload and "text" in r.payload:
                contexts.append(r.payload["text"])

        if not contexts:
            answer = "Bu bilgi sağlanan belgelerde bulunmamaktadır."
        else:
            prompt = build_prompt(question, contexts)
            answer = generate_with_hf(prompt)

        result = {
            "type": q_type,
            "question": question,
            "retrieved_chunks": retrieved_chunks,
            "final_answer": answer
        }

        results.append(result)

    # Save results
    os.makedirs("log", exist_ok=True)

    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nEvaluation finished.")
    print("Results saved to:", RESULT_FILE)


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    evaluate()