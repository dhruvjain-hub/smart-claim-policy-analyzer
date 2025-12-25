from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval import retrieve_relevant_info
from ingest_documents import ingest_documents
from groq_helper import query_groq_with_context

app = Flask(__name__)
CORS(app)

# Ingest documents on startup if not already done
if not os.path.exists('vectorstore'):
    print("Ingesting documents...")
    ingest_documents()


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


@app.route('/')
def dashboard():
    dashboard_path = os.path.join(os.path.dirname(__file__), '..', 'dashboard.html')
    return send_file(dashboard_path)


@app.route('/retrieve', methods=['POST'])
def retrieve():
    """
    API endpoint for retrieving relevant knowledge based on case context.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    results = retrieve_relevant_info(data)
    return jsonify({"results": results})


@app.route('/query', methods=['POST'])
def query():
    """
    API endpoint for AI Q&A using STRICTLY filtered policy context.
    Expects JSON payload: {"question": "..."}
    """
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "No question provided"}), 400

    question = data['question']

    # 🔥 AUTO-DETECT CLAIM TYPE FROM QUESTION
    claim_type = detect_claim_type(question)

    case_context = {
        "claim_type": claim_type,
        "state": ""  # state optional for AI Q&A
    }

    # 🔥 RETRIEVE ONLY RELEVANT CLAUSES
    results = retrieve_relevant_info(case_context)

    if not results:
        return jsonify({
            "response": "The policy does not specify information relevant to this question.",
            "context_used": []
        })

    # 🔥 BUILD CLEAN CONTEXT FOR AI
    context_text = "\n".join(
        [f"{r['citation']}: {r['text']}" for r in results]
    )

    # 🔥 STRICT, GROUNDED PROMPT
    prompt = f"""
You are an insurance policy assistant.

Answer the question ONLY using the policy clauses provided below.
Do NOT use any external knowledge.
If the answer is not present in the clauses, say:
"The policy does not specify this information."

Policy Clauses:
{context_text}

Question:
{question}

Answer:
"""

    try:
        response = query_groq_with_context(prompt, "")
        return jsonify({
            "response": response,
            "context_used": results
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5000)
