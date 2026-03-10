from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")
DATABASE = os.getenv("neo4j_DATABASE", "neo4j")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

def get_side_effects(drug):

    query = """
    MATCH (d:Drug {name:$drug})-[:HAS_SIDE_EFFECT]->(s)
    RETURN s.name AS effect
    """

    with driver.session(database=DATABASE) as session:
        result = session.run(query, drug=drug)

        return [r["effect"] for r in result]


# Use an actual drug name from your database
drug_name = "% 0.4 LİDODEKS % 5 DEKSTROZ İÇİNDE İ.V. İNFÜZYON İÇİN ÇÖZELTİ"
print(f"Drug: {drug_name}")
print(f"Side Effects: {get_side_effects(drug_name)}")