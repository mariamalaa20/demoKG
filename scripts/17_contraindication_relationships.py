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

# Contraindication-related rows
contra_rows = df[df["question"].str.contains(
    "kullanma|kullanılmamalı|kullanilmamali|kimler kullanmamalı|kimler kullanmamali|kullanılmamalıdır|kullanilmamalidir",
    case=False,
    na=False
)]

print(f"Contraindication rows found: {len(contra_rows)}")


def extract_contras(text: str):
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
    for _, row in contra_rows.iterrows():
        drug_name = str(row["ilac_adi"]).strip()
        contra_text = row["answer"]

        contraindications = extract_contras(contra_text)

        for contra in contraindications:
            session.run(
                """
                MATCH (d:Drug {name:$drug})
                MERGE (c:Contraindication {name:$contra})
                MERGE (d)-[:CONTRAINDICATED_FOR]->(c)
                """,
                drug=drug_name,
                contra=contra
            )

print("Drug → Contraindication relationships created successfully")

driver.close()