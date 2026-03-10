import pandas as pd
import re
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os

load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

df = pd.read_csv("data/50_medicines.csv")

# Filter rows where question contains "etken" (active ingredient)
ingredient_rows = df[df["question"].str.contains("etken", case=False, na=False)]

print(f"Ingredient rows found: {len(ingredient_rows)}")

DATABASE = os.getenv("neo4j_DATABASE", "neo4j")

def extract_ingredients(text):

    if pd.isna(text):
        return []

    ingredients = re.split(r",|;|\n|-", text)

    cleaned = []

    for ing in ingredients:
        ing = ing.strip()

        if len(ing) > 2:
            cleaned.append(ing)

    return cleaned


with driver.session(database=DATABASE) as session:

    for _, row in ingredient_rows.iterrows():

        drug_name = row["ilac_adi"]
        ingredient_text = row["answer"]

        ingredients = extract_ingredients(ingredient_text)

        for ingredient in ingredients:

            session.run(
                """
                MATCH (d:Drug {name:$drug})
                MERGE (i:Ingredient {name:$ingredient})
                MERGE (d)-[:CONTAINS]->(i)
                """,
                drug=drug_name,
                ingredient=ingredient
            )

print("Ingredients inserted successfully")

driver.close()