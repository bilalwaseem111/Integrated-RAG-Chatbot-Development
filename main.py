from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Qdrant # type: ignore
from langchain.chains import RetrievalQA # type: ignore
from qdrant_client import QdrantClient
from dotenv import load_dotenv
import os

load_dotenv()

app = FastAPI(title="Integrated RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = Qdrant(
    client=client,
    collection_name="published_book_rag",
    embedding=embeddings
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    return_source_documents=True
)

@app.post("/add-text")
def add_text(
    text: str = Form(...),
    chapter: str = Form("unknown")
):
    vectorstore.add_texts(
        texts=[text],
        metadatas=[{"chapter": chapter}]
    )
    return {"status": "Text added successfully"}

@app.post("/ask")
def ask(question: str = Form(...)):
    result = qa_chain(question)
    return {
        "answer": result["result"],
        "sources": [
            doc.metadata for doc in result["source_documents"]
        ]
    }

@app.post("/ask-from-selection")
def ask_from_selection(
    question: str = Form(...),
    selected_text: str = Form(...)
):
    prompt = f"""
You must answer ONLY from the provided text.
If the answer is not present, reply exactly:
"I don't know based on the provided text."

TEXT:
{selected_text}

QUESTION:
{question}
"""
    response = llm.invoke(prompt)
    return {"answer": response.content}
