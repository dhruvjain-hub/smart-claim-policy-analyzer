"""Helper module for Groq API integration."""
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

def get_groq_client():
    """Initialize and return Groq client."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    return Groq(api_key=api_key)

def query_groq(message: str, model: str = "llama-3.3-70b-versatile", system_prompt: str = None):
    """
    Query Groq API with a message.
    
    Args:
        message: User message to send
        model: Groq model to use (default: mixtral-8x7b-32768)
        system_prompt: Optional system prompt to set context
    
    Returns:
        str: Response from Groq
    """
    client = get_groq_client()
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": message})
    
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1024,
        temperature=0.7
    )
    
    return response.choices[0].message.content

def query_groq_with_context(context: str, question: str, model: str = "llama-3.3-70b-versatile"):
    """
    Query Groq with retrieved context (for RAG applications).
    
    Args:
        context: Retrieved context from vector store
        question: User's question
        model: Groq model to use
    
    Returns:
        str: Response from Groq
    """
    system_prompt = "You are a helpful assistant. Answer questions based on the provided context."
    
    message = f"""Context:
{context}

Question: {question}

Please answer the question based on the context provided."""
    
    return query_groq(message, model=model, system_prompt=system_prompt)
