import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")
DATABASE = os.getenv("neo4j_DATABASE", "neo4j")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

df = pd.read_csv("data/50_medicines.csv")

# detect rows about side effects
side_rows = df[df["question"].str.contains("yan etki", case=False, na=False)]

print(f"Found {len(side_rows)} side effect rows")

with driver.session(database=DATABASE) as session:

    for _, row in side_rows.iterrows():

        drug = str(row["ilac_adi"]).strip()
        effect = str(row["answer"]).strip()

        session.run("""
        MATCH (d:Drug {name:$drug})
        MERGE (s:SideEffect {name:$effect})
        MERGE (d)-[:HAS_SIDE_EFFECT]->(s)
        """,
        drug=drug,
        effect=effect
        )

print("Drug → SideEffect relationships created")

driver.close()