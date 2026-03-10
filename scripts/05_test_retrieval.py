import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# -----------------------------
# Load environment
# -----------------------------
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

COLLECTION_NAME = "medical_rag"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"


def main():
    print("🔄 Loading model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("🔌 Connecting to Qdrant...")
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    )

    query = input("🔎 Enter your medical question: ")

    query_vector = model.encode(query).tolist()

    results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=5
).points

    print("\n📌 Top Results:\n")

    for i, r in enumerate(results):
        print("=" * 60)
        print(f"Result {i+1}")
        print("Drug:", r.payload["drug_name"])
        print("Score:", r.score)
        print("Text Preview:")
        print(r.payload["text"][:600])
        print("=" * 60)


if __name__ == "__main__":
    main()