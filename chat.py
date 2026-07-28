import os
import sys
from datetime import datetime

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Bot Configuration
BOT_NAME = "SPR Bot"
VERSION = "1.1"


# 1. MODELS
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="llama3.2", temperature=0)


# 2. LOAD DOCUMENTS
docs_path = "./offlinecricbot"
data = []

if not os.path.exists(docs_path):
    print("❌ Docs folder not found!")
    sys.exit()

print(f"--- Scanning: {os.path.abspath(docs_path)} ---")

for file in os.listdir(docs_path):
    file_path = os.path.join(docs_path, file)

    try:
        if file.lower().endswith((".txt", ".md")):
            print(f"--- Loading Text: {file} ---")
            loader = TextLoader(file_path, encoding="utf-8")
            data.extend(loader.load())

        elif file.lower().endswith(".pdf"):
            print(f"--- Loading PDF: {file} ---")
            loader = PyPDFLoader(file_path)
            data.extend(loader.load())

    except Exception as e:
        print(f"--- Skipped {file}: {e} ---")


if not data:
    print("\n❌ No text found in files!")
    sys.exit()


# 3. CHUNKING
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(data)

print(f"--- Created {len(chunks)} text chunks ---")


# 4. VECTOR DATABASE
print("--- Indexing into ChromaDB ---")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)


# 5. CHAT LOOP
print(
    f"\n--- ✅ {BOT_NAME} is Online! Version {VERSION} ---"
)
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


while True:
    try:
        query = input("\n[You]: ")

        if query.lower() == "exit":
            print("Closing bot...")
            break

        docs = vector_db.similarity_search(query, k=3)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = (
            f"Answer strictly using this context:\n"
            f"{context}\n\n"
            f"Question: {query}"
        )

        response = llm.invoke(prompt)

        print(f"\n[{BOT_NAME}]: {response.content}")

    except KeyboardInterrupt:
        print("\nBot stopped.")
        break

    except Exception as e:
        print(f"Error: {e}")