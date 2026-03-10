import os
import re
from typing import List, Dict, Optional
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

if not URI or not USER or not PASSWORD:
    raise ValueError("Neo4j environment variables are missing. Check your .env file.")


# ==============================
# Neo4j Driver
# ==============================

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))


# ==============================
# Helper: normalize text
# ==============================

def normalize_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


# ==============================
# Helper: extract drug name from question
# ==============================

def extract_drug_name(question: str, known_drugs: Optional[List[str]] = None) -> Optional[str]:
    """
    Tries to find the drug name inside the user's question.
    If known_drugs is provided, it checks whether any known drug appears in the question.
    Also supports partial matching for cases where user mentions part of the drug name.
    """
    question_norm = normalize_text(question).lower()

    if known_drugs:
        # First try exact match
        for drug in known_drugs:
            if normalize_text(drug).lower() in question_norm:
                return drug
        
        # Then try partial match - check if any significant word from the drug name appears
        for drug in known_drugs:
            drug_words = normalize_text(drug).lower().split()
            # Look for significant words (longer than 4 chars, not common words)
            common_words = {"için", "icin", "sudaki", "içinde", "icinde", "çözeltisi", "cozeltisi", "solüsyonu", "solusyonu"}
            for word in drug_words:
                if len(word) > 4 and word not in common_words:
                    if word in question_norm:
                        return drug

    return None


# ==============================
# Helper: detect query type
# ==============================

def detect_query_type(question: str) -> str:
    """
    Returns one of:
    - ingredient
    - side_effect
    - usage
    - contraindication
    - unknown
    """
    q = normalize_text(question).lower()

    ingredient_patterns = [
        "etken madde",
        "içeri",
        "iceri",
        "contains",
        "ingredient"
    ]

    side_effect_patterns = [
        "yan etki",
        "yan etk",
        "side effect"
    ]

    usage_patterns = [
        "ne için",
        "ne icin",
        "hangi durum",
        "kullanılır",
        "kullanilir",
        "used for",
        "what is it used for"
    ]

    contraindication_patterns = [
        "kimler kullanmamalı",
        "kimler kullanmamali",
        "kullanmamalı",
        "kullanmamali",
        "kullanılmamalı",
        "kullanilmamali",
        "kullanılmamalıdır",
        "kullanilmamalidir",
        "contraindication",
        "who should not use"
    ]

    if any(p in q for p in ingredient_patterns):
        return "ingredient"
    if any(p in q for p in side_effect_patterns):
        return "side_effect"
    if any(p in q for p in usage_patterns):
        return "usage"
    if any(p in q for p in contraindication_patterns):
        return "contraindication"

    return "unknown"


# ==============================
# Get all drug names from graph
# ==============================

def get_all_drug_names() -> List[str]:
    query = """
    MATCH (d:Drug)
    RETURN d.name AS drug
    ORDER BY d.name
    """
    with driver.session(database=DATABASE) as session:
        result = session.run(query)
        return [record["drug"] for record in result if record["drug"]]


# ==============================
# KG query functions
# ==============================

def get_ingredients(drug_name: str) -> List[str]:
    query = """
    MATCH (d:Drug {name:$drug})-[:CONTAINS]->(i:Ingredient)
    RETURN DISTINCT i.name AS value
    ORDER BY value
    """
    with driver.session(database=DATABASE) as session:
        result = session.run(query, drug=drug_name)
        return [record["value"] for record in result if record["value"]]


def get_side_effects(drug_name: str) -> List[str]:
    query = """
    MATCH (d:Drug {name:$drug})-[:HAS_SIDE_EFFECT]->(s:SideEffect)
    RETURN DISTINCT s.name AS value
    ORDER BY value
    """
    with driver.session(database=DATABASE) as session:
        result = session.run(query, drug=drug_name)
        return [record["value"] for record in result if record["value"]]


def get_usages(drug_name: str) -> List[str]:
    query = """
    MATCH (d:Drug {name:$drug})-[:USED_FOR]->(u:Usage)
    RETURN DISTINCT u.name AS value
    ORDER BY value
    """
    with driver.session(database=DATABASE) as session:
        result = session.run(query, drug=drug_name)
        return [record["value"] for record in result if record["value"]]


def get_contraindications(drug_name: str) -> List[str]:
    query = """
    MATCH (d:Drug {name:$drug})-[:CONTRAINDICATED_FOR]->(c:Contraindication)
    RETURN DISTINCT c.name AS value
    ORDER BY value
    """
    with driver.session(database=DATABASE) as session:
        result = session.run(query, drug=drug_name)
        return [record["value"] for record in result if record["value"]]


# ==============================
# Unified KG retriever
# ==============================

def retrieve_kg_context(question: str, drug_name: Optional[str] = None) -> Dict:
    """
    Main function for KG retrieval.
    Returns a dictionary containing:
    - drug
    - query_type
    - results
    - context
    """

    question = normalize_text(question)
    query_type = detect_query_type(question)

    if not drug_name:
        known_drugs = get_all_drug_names()
        drug_name = extract_drug_name(question, known_drugs)

    if not drug_name:
        return {
            "drug": None,
            "query_type": query_type,
            "results": [],
            "context": "No drug name could be identified from the question."
        }

    results = []

    if query_type == "ingredient":
        results = get_ingredients(drug_name)

    elif query_type == "side_effect":
        results = get_side_effects(drug_name)

    elif query_type == "usage":
        results = get_usages(drug_name)

    elif query_type == "contraindication":
        results = get_contraindications(drug_name)

    else:
        # fallback: retrieve all available graph info
        ingredients = get_ingredients(drug_name)
        side_effects = get_side_effects(drug_name)
        usages = get_usages(drug_name)
        contraindications = get_contraindications(drug_name)

        context_parts = [f"Drug: {drug_name}"]

        if ingredients:
            context_parts.append("Ingredients: " + "; ".join(ingredients))
        if side_effects:
            context_parts.append("Side Effects: " + "; ".join(side_effects))
        if usages:
            context_parts.append("Usage: " + "; ".join(usages))
        if contraindications:
            context_parts.append("Contraindications: " + "; ".join(contraindications))

        final_context = "\n".join(context_parts)

        return {
            "drug": drug_name,
            "query_type": "all",
            "results": {
                "ingredients": ingredients,
                "side_effects": side_effects,
                "usages": usages,
                "contraindications": contraindications
            },
            "context": final_context
        }

    if results:
        if query_type == "ingredient":
            prefix = f"Active ingredients of {drug_name}: "
        elif query_type == "side_effect":
            prefix = f"Side effects of {drug_name}: "
        elif query_type == "usage":
            prefix = f"Usage information for {drug_name}: "
        elif query_type == "contraindication":
            prefix = f"Contraindications of {drug_name}: "
        else:
            prefix = f"Knowledge graph information for {drug_name}: "

        context = prefix + "; ".join(results)

    else:
        context = f"No {query_type} information found in the knowledge graph for {drug_name}."

    return {
        "drug": drug_name,
        "query_type": query_type,
        "results": results,
        "context": context
    }


# ==============================
# Optional: close driver
# ==============================

def close_driver():
    driver.close()


# ==============================
# Test section
# ==============================

if __name__ == "__main__":
    # First, show available drugs
    print("Available drugs in the database:")
    drugs = get_all_drug_names()
    for i, drug in enumerate(drugs[:5]):
        print(f"  {i+1}. {drug}")
    print(f"  ... and {len(drugs) - 5} more\n")
    
    # Use actual drug names from the database for testing
    test_drug = drugs[0] if drugs else "Unknown Drug"
    
    test_questions = [
        f"{test_drug} yan etkileri nelerdir?",
        f"{test_drug} etken maddesi nedir?",
        f"{test_drug} ne için kullanılır?",
        f"{test_drug} kimler kullanmamalı?",
        f"{test_drug} hakkında bilgi ver",
        "DEKSTROZ yan etkileri nelerdir?",  # partial match test
    ]

    for q in test_questions:
        print("\n" + "=" * 60)
        print("Question:", q)
        output = retrieve_kg_context(q)
        print("Drug:", output["drug"])
        print("Query Type:", output["query_type"])
        print("Context:", output["context"][:500] + "..." if len(output["context"]) > 500 else output["context"])

    close_driver()