import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

# Load environment variables
load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

driver.verify_connectivity()
print("Connected to Neo4j successfully")

# Load CSV
df = pd.read_csv("data/50_medicines.csv")

# Filter ingredient rows
ingredient_rows = df[df["question"].str.contains("etken", case=False, na=False)]

print(f"Rows found: {len(ingredient_rows)}")

with driver.session() as session:

    for _, row in ingredient_rows.iterrows():

        drug = str(row["ilac_adi"]).strip()
        ingredient = str(row["answer"]).strip()

        session.run("""
        MATCH (d:Drug {name:$drug})
        MERGE (i:Ingredient {name:$ingredient})
        MERGE (d)-[:CONTAINS]->(i)
        """,
        drug=drug,
        ingredient=ingredient
        )

print("Drug → Ingredient relationships created successfully")

driver.close()