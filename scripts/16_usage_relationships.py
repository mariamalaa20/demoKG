import os
import re
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

df = pd.read_csv("data/50_medicines.csv")
df.columns = df.columns.str.lower().str.strip()

# Usage-related rows
usage_rows = df[df["question"].str.contains(
    "kullanılır|kullanilir|ne için|ne icin|hangi durumlarda",
    case=False,
    na=False
)]

print(f"Usage rows found: {len(usage_rows)}")


def extract_usages(text: str):
    if pd.isna(text):
        return []

    parts = re.split(r",|;|\n|-|•", str(text))
    cleaned = []

    for part in parts:
        part = part.strip()
        if len(part) > 3:
            cleaned.append(part)

    return cleaned


with driver.session() as session:
    for _, row in usage_rows.iterrows():
        drug_name = str(row["ilac_adi"]).strip()
        usage_text = row["answer"]

        usages = extract_usages(usage_text)

        for usage in usages:
            session.run(
                """
                MATCH (d:Drug {name:$drug})
                MERGE (u:Usage {name:$usage})
                MERGE (d)-[:USED_FOR]->(u)
                """,
                drug=drug_name,
                usage=usage
            )

print("Drug → Usage relationships created successfully")

driver.close()