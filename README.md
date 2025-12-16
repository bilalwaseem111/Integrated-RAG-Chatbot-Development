# Integrated RAG Chatbot for Published Book

This project implements a Retrieval-Augmented Generation (RAG) chatbot
embedded within a published book environment.

## Technologies Used
- FastAPI
- LangChain
- OpenAI API
- Qdrant Cloud (Free Tier)

## Features
- Add book text (chapter-wise)
- Ask questions from the entire book
- Ask questions ONLY from selected text
- Ensures answers are grounded in source content

## Run Instructions

1. Create virtual environment
2. Install dependencies
   pip install -r requirements.txt
3. Add environment variables in .env
4. Run server
   uvicorn main:app --reload

Open:
http://127.0.0.1:8000/docs
