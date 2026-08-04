from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from pathlib import Path

# splitting and chunking and storing

def vector_embeddings(documents, pdf_path):
    persist_dir = f"chroma_db/{Path(pdf_path).stem}"
    embedding = OllamaEmbeddings(model="nomic-embed-text", show_progress=True)

    if Path(persist_dir).exists():
        print(f"Found existing vector store for {Path(pdf_path).name}, loading...")
        return Chroma(
            persist_directory=persist_dir,
            embedding_function=embedding,
            collection_name="local_rag"
        )

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        collection_name="local_rag",
        persist_directory=persist_dir
    )
    return vector_db