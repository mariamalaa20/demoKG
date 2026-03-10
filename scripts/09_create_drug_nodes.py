
import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

# ==============================
# Load environment variables
# ==============================

load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")
DATABASE = os.getenv("neo4j_DATABASE", "neo4j")

AUTH = (USER, PASSWORD)

# ==============================
# Connect to Neo4j
# ==============================

driver = GraphDatabase.driver(URI, auth=AUTH)

driver.verify_connectivity()
print("Connected to Neo4j successfully")

# ==============================
# Load the medicines dataset
# ==============================

df = pd.read_csv("data/50_medicines.csv")

drugs = df["ilac_adi"].dropna().unique()

print(f"Found {len(drugs)} unique drugs")

# ==============================
# Insert Drug nodes
# ==============================

for drug in drugs:

    driver.execute_query(
        """
        MERGE (d:Drug {name:$name})
        """,
        name=drug,
        database_=DATABASE
    )

print("Drug nodes created successfully")

# ==============================
# Close connection
# ==============================

driver.close()