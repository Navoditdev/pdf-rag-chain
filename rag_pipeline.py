def create_retriever(vector_db):
    retriever = vector_db.as_retriever(
        search_kwargs = {"k":4}
    )
    return retriever
    

from langchain_core.prompts import ChatPromptTemplate

def create_prompt():
    return ChatPromptTemplate.from_template(
        """
        You are an ai assistant
        Answer the user's question ONLY with the information provided
        If answer could not be found in the context simply answer:
        'I could not find the answer in the document'
        Context:
        {context}
        Question:
        {question}
        Answer:
        """
    )

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
def create_rag_chain(retriever,llm,prompt):
    rag_chain = (
        {
            "context" : retriever | format_docs,
            "question" :RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

