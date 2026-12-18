
# 📚 Document Q&A Chatbot

An AI-powered Document Question Answering application built using
Python, Streamlit, LangChain, Google Gemini and Retrieval-Augmented
Generation (RAG).

## Features

- Upload PDF documents
- Extract PDF text using PyPDFLoader
- Split documents into smaller chunks
- Generate semantic embeddings using Gemini
- Store embeddings in an in-memory vector database
- Retrieve relevant document passages
- Generate answers using Google Gemini
- Display source page references
- Interactive Streamlit chatbot interface

## Technology Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- Google Generative AI Embeddings
- InMemoryVectorStore
- PyPDF

## Architecture

PDF Upload → Text Extraction → Text Splitting →
Embeddings → Vector Database → Similarity Search →
Gemini LLM → Answer with Source References

## Installation

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Create a .env file and add:

   GOOGLE_API_KEY=your_api_key

5. Run the application:

   streamlit run streamlit_app.py

## Deployment

Deployed using Streamlit Community Cloud.

## Author

Diptesh Bhattacharyya
