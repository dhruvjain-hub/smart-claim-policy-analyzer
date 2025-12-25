import re
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def extract_citation_from_text(text):
    match = re.search(r'Page (\d+), Paragraph (\d+)', text)
    if match:
        return f"Page {match.group(1)}, Paragraph {match.group(2)}"
    return "Unknown"


def relevance_score(text, claim_type, state):
    score = 0
    text_lower = text.lower()

    # 🔥 Claim type is MOST important
    if claim_type.lower() in text_lower:
        score += 10

        # 🌍 State priority only if claim type matches
        if state.lower() in text_lower:
            score += 5

    return score


def retrieve_relevant_info(case_context):
    """Retrieve relevant policy clauses based on case context."""
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(
            "vectorstore",
            embeddings,
            allow_dangerous_deserialization=True
        )

        claim_type = case_context.get("claim_type", "").strip()
        state = case_context.get("state", "").strip()

        query = f"{claim_type} insurance policy clauses for {state}"
        docs = vectorstore.similarity_search(query, k=10)

        results = []

        for doc in docs:
            text = doc.page_content.strip()
            text_lower = text.lower()

            # ❌ Skip title / invalid chunks
            if "page" not in text_lower or "paragraph" not in text_lower:
                continue

            # ❌ STRICT CLAIM TYPE FILTER
            # Fire search → Flood clauses will NEVER pass
            if claim_type.lower() not in text_lower:
                continue

            score = relevance_score(text, claim_type, state)
            if score == 0:
                continue

            citation = extract_citation_from_text(text)

            results.append({
                "text": text,
                "citation": citation,
                "score": score
            })

        # ⭐ Sort by relevance
        results.sort(key=lambda x: x["score"], reverse=True)

        # Clean final output
        final_results = [
            {
                "text": r["text"],
                "citation": r["citation"]
            }
            for r in results[:5]
        ]

        return final_results

    except Exception as e:
        return [{"error": str(e)}]
