# Healper functions from Unstructured liberary
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.document_loaders import OnlinePDFLoader
from pathlib import Path

def upload_Pdf():
    pdf_path = input("Enter the path of the PDF file: ")

    path  = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError("Pdf not found")
    
    loader = UnstructuredPDFLoader(str(path))
    return loader.load()





    