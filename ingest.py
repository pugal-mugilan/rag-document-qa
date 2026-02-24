import os
from google import genai
from google.genai import types
import chromadb
import pypdf

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Initialize ChromaDB — this is your local vector database
# It stores data in a folder called "chroma_db"
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")


def load_pdf(filepath):
    """Extract text from a PDF file."""
    reader = pypdf.PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into overlapping chunks.
    overlap ensures we don't lose context at chunk boundaries.
    Think of it like a sliding window over the text.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def embed_text(text):
    """Convert text into a vector (list of numbers) using Gemini embeddings."""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return response.embeddings[0].values


def ingest_document(filepath):
    """Full pipeline: load → chunk → embed → store."""
    print(f"📄 Loading {filepath}...")
    text = load_pdf(filepath)
    print(f"✅ Extracted {len(text)} characters")

    print("✂️  Chunking text...")
    chunks = chunk_text(text)
    print(f"✅ Created {len(chunks)} chunks")

    print("🔢 Embedding and storing chunks...")
    for i, chunk in enumerate(chunks):
        embedding = embed_text(chunk)
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk]
        )
        if i % 10 == 0:
            print(f"   {i}/{len(chunks)} chunks processed...")

    print(f"✅ Done! {len(chunks)} chunks stored in ChromaDB")


if __name__ == "__main__":
    ingest_document("documents/attention_is_all_you_need.pdf")



