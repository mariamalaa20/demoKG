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

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

driver.verify_connectivity()
print("Neo4j bağlantısı başarılı")

# ==============================
# CSV yükle
# ==============================
df = pd.read_csv("data/50_medicines.csv")

# Soru içinde 'etken' geçenleri filtrele
ingredient_rows = df[df["question"].str.contains("etken", case=False, na=False)]

print(f"Ingredient satır sayısı: {len(ingredient_rows)}")

# ==============================
# Ingredient node oluştur
# ==============================
for _, row in ingredient_rows.iterrows():
    ingredient_text = str(row["answer"]).strip()

    driver.execute_query(
        """
        MERGE (i:Ingredient {name:$name})
        """,
        name=ingredient_text,
        database_=DATABASE
    )

print("Ingredient node'ları oluşturuldu")

driver.close()