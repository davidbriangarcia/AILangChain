from fastapi import FastAPI
from langchain.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langserve import add_routes
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import OllamaEmbeddings

load_dotenv()

# 1. Create prompt template
prompt = ChatPromptTemplate.from_template("tell me a joke about {topic}")

# 2. Create model
model = ChatOllama(model="gemma3:1b", base_url="http://ollama-general:11434")

# 3. Create chain
chain = prompt | model

# 4. App definition
app = FastAPI(
    title="LangChain Server",
    version="1.0",
    description="A simple api server using Langchain's Runnable interfaces",
)

# Qdrant Integration
# Initialize Qdrant client
qdrant_client = QdrantClient(host="qdrant", port=6333)

# Create embedding function
embeddings = OllamaEmbeddings(model="gemma3:1b", base_url="http://ollama-general:11434")

# Create Qdrant vector store
vectorstore = QdrantVectorStore(client=qdrant_client, collection_name="my_documents", embeddings=embeddings)

# Add some dummy documents for demonstration
dummy_documents = [
    "The quick brown fox jumps over the lazy dog.",
    "Artificial intelligence is a rapidly evolving field.",
    "LangChain simplifies the development of LLM-powered applications.",
    "Qdrant is a vector database for similarity search."
]

# Check if collection exists and has documents, if not, add them
if not qdrant_client.collection_exists(collection_name="my_documents") or qdrant_client.count(collection_name="my_documents").count == 0:
    vectorstore.add_texts(dummy_documents)
    print("Added dummy documents to Qdrant.")
else:
    print("Qdrant collection 'my_documents' already exists and has documents.")

# Create a retriever
retriever = vectorstore.as_retriever()

# RAG Prompt
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know."),
    ("human", "{context}\n\nQuestion: {question}")
])

# RAG Chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()} 
    | rag_prompt 
    | model 
    | StrOutputParser()
)

# 5. Adding chain routes
add_routes(
    app,
    chain,
    path="/chain",
)

add_routes(
    app,
    rag_chain,
    path="/rag",
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)