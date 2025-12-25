import os
import sys
sys.path.append('.')

from ingest_documents import ingest_documents
from retrieval import retrieve_relevant_info
from dotenv import load_dotenv

load_dotenv()


def detect_claim_type(question: str) -> str:
    q = question.lower()
    if "flood" in q:
        return "Flood"
    if "fire" in q:
        return "Fire"
    if "theft" in q:
        return "Theft"
    if "accident" in q:
        return "Accident"
    if "hurricane" in q:
        return "Hurricane"
    return ""


def generate_ai_response(question: str, clauses: list) -> str:
    if not clauses:
        return "The policy does not specify information relevant to this question."

    answer_lines = []

    for c in clauses:
        answer_lines.append(c["text"])

    # Simple grounded synthesis (LLM-style but deterministic)
    response = (
        "Based on the policy clauses, the following information applies:\n\n"
        + " ".join(answer_lines)
    )

    return response


def main():
    # Ingest documents if vectorstore doesn't exist
    if not os.path.exists('vectorstore'):
        print("Ingesting documents...")
        ingest_documents()
    else:
        print("Vectorstore already exists. Skipping ingestion.")

    # 🔹 USER QUESTION (AI QUERY)
    question = "What are the coverage requirements for flood claims?"

    print(f"\nAI Question:\n{question}\n")

    # 🔹 Detect claim type from question
    claim_type = detect_claim_type(question)

    case_context = {
        "claim_type": claim_type,
        "state": ""  # state optional for AI Q&A
    }

    # 🔹 Retrieve ONLY relevant clauses
    clauses = retrieve_relevant_info(case_context)

    # 🔹 Generate grounded AI response
    ai_response = generate_ai_response(question, clauses)

    print("🤖 AI Response:\n")
    print(ai_response)

    print("\n📚 Context Used:")
    for i, c in enumerate(clauses, 1):
        print(f"[{i}] {c['citation']}")


if __name__ == "__main__":
    main()
