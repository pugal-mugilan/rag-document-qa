import os
import time
import re
from google import genai
from google.genai import errors
import chromadb

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")


def query(question, max_retries=3):
    # Step 1 - embed the question
    question_embedding = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question
    )

    # Step 2 - search ChromaDB for relevant chunks
    results = collection.query(
        query_embeddings=[question_embedding.embeddings[0].values],
        n_results=5  # Increased from 3 to 5 for better context
    )

    # Step 3 - extract text from results
    context = "\n\n".join(results["documents"][0])

    # Step 4 - send question + context to Gemini with retry logic
    prompt = f"""Answer this question using the context below.

Context: {context}

Question: {question}"""

    # Retry loop for rate limiting
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            return response.text

        except errors.ClientError as e:
            if '429' in str(e) or 'RESOURCE_EXHAUSTED' in str(e):
                # Extract wait time from error message
                match = re.search(r'(\d+\.?\d*)s', str(e))
                wait_time = float(match.group(1)) if match else 10

                if attempt < max_retries - 1:
                    print(f"\n⏳ Rate limit hit. Waiting {wait_time:.1f} seconds...")
                    time.sleep(wait_time + 1)  # Add 1 second buffer
                else:
                    print("\n❌ Rate limit exceeded. Please try again later.")
                    return "Rate limit exceeded. Please wait a few moments and try again."
            else:
                raise  # Re-raise if it's a different error


if __name__ == "__main__":
    print("📚 RAG Query System — Attention Is All You Need")
    print("Type 'quit' to exit\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ["quit", "exit"]:
            break
        if not question:
            continue
        answer = query(question)
        print(f"\nAnswer: {answer}\n")