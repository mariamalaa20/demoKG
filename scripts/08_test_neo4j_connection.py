import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

URI = os.getenv("neo4j_URI")
USER = os.getenv("neo4j_USER")
PASSWORD = os.getenv("neo4j_PASSWORD")

print(f"Connecting to: {URI}")
print(f"User: {USER}")

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

driver.verify_connectivity()

print("Neo4j connection successful")

driver.close()