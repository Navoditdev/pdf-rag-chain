from upload_pdf import upload_Pdf
from vector_embeddings import vector_embeddings
from rag_pipeline import (
    create_prompt,
    create_rag_chain,
    create_retriever
)
pdf_path, documents = upload_Pdf()
vector_db = vector_embeddings(documents, pdf_path)
retriever = create_retriever(vector_db)

from langchain_ollama import ChatOllama
llm = ChatOllama(model = "llama3.2")
prompt = create_prompt()

rag = create_rag_chain(retriever,llm,prompt)

while True:
    question = input("\n Ask any question or type exit: ")
    if question.lower() == "exit":
        break
    print(rag.invoke(question))

