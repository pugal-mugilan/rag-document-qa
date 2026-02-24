# RAG Document Q&A System

A Retrieval-Augmented Generation (RAG) application that enables natural language question answering over PDF documents using vector embeddings and semantic search.

## Overview

This project demonstrates a complete RAG pipeline that:
- Extracts and processes text from PDF documents
- Creates vector embeddings for semantic search
- Retrieves relevant context based on questions
- Generates accurate answers using an LLM

Built with Google Gemini API and ChromaDB vector database.

## Features

- PDF document ingestion with text extraction
- Semantic chunking with configurable overlap
- Vector embeddings for meaning-based search
- Persistent vector storage with ChromaDB
- Interactive CLI question-answering interface
- Automatic rate limit handling

## Prerequisites

- Python 3.11+
- Google Gemini API key (free tier available)

## Installation

1. Clone the repository
```bash
git clone https://github.com/pugal-mugilan/ai-engineering-portfolio.git
cd ai-engineering-portfolio/project2-rag
```

2. Create and activate virtual environment
```bash
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Set up API key
```bash
export GEMINI_API_KEY="your-api-key-here"
```

Get your free API key at [Google AI Studio](https://aistudio.google.com)

## Usage

### 1. Ingest Documents

Place your PDF files in the `documents/` directory, then run:

```bash
python ingest.py
```

This will process the PDF, create embeddings, and store them in the vector database.

### 2. Ask Questions

```bash
python query.py
```

Example session:
```
📚 RAG Query System — Attention Is All You Need
Type 'quit' to exit

You: What is the attention mechanism?
Answer: The attention mechanism is a method that computes...

You: What were the BLEU scores?
Answer: The BLEU scores were 28.4 for English-to-German...
```

## Project Structure

```
project2-rag/
├── ingest.py           # Document processing and embedding
├── query.py            # Question answering interface
├── documents/          # Place PDF files here
├── chroma_db/          # Vector database (auto-generated)
├── requirements.txt    # Python dependencies
└── README.md
```

## How It Works

### Ingestion Pipeline
1. Extract text from PDF using PyPDF
2. Split text into 500-character chunks with 50-character overlap
3. Generate embeddings using Gemini embedding model
4. Store vectors in ChromaDB for fast retrieval

### Query Pipeline
1. Embed user question into vector space
2. Search ChromaDB for top 5 semantically similar chunks
3. Construct prompt with retrieved context
4. Generate answer using Gemini LLM

## Configuration

Key parameters in `ingest.py`:
```python
chunk_size = 500      # Characters per chunk
overlap = 50          # Overlap between chunks
```

Key parameters in `query.py`:
```python
n_results = 5         # Number of chunks to retrieve
```

## Technical Stack

- **Python 3.11** - Programming language
- **Google Gemini API** - Embeddings and text generation
- **ChromaDB** - Vector database
- **PyPDF** - PDF text extraction

## Dependencies

```
google-genai>=1.64.0
chromadb>=0.4.0
pypdf>=3.0.0
```

## API Costs

This project uses Google Gemini's free tier:
- Embeddings: Free up to rate limits
- Text generation: 20 requests/minute (free tier)

The code includes automatic retry logic to handle rate limits.

## Troubleshooting

**"I don't know" responses**
- Ensure your PDF was ingested correctly
- Try increasing `n_results` in query.py
- Check that relevant information exists in the document

**Rate limit errors**
- The code automatically retries after the specified wait time
- For unlimited usage, consider using Ollama (local LLM)

**Import errors**
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

## Future Enhancements

- [ ] Support for multiple document formats (Word, HTML, TXT)
- [ ] Web interface using Streamlit or Gradio
- [ ] Multi-document querying
- [ ] Metadata filtering (date, author, etc.)
- [ ] Conversation history and follow-up questions

## Author

Pugal Mugilan - [GitHub](https://github.com/pugal-mugilan)

Part of my AI Engineering learning portfolio.