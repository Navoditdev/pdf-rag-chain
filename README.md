# Pdf-rag-chain
A local, private Retrieval-Augmented Generation (RAG) pipeline for your pdf documents that runs compltely locally no API keys required via [Ollama](https://ollama.com).

Enter the path of you pdf in the cli and chat with the model which is answer based only on the information provided in the document.

## Features

- PDF ingestion via `UnstructuredPDFLoader`
- Recursive text chunking (500 chars, 50 overlap)
- Local embeddings with Ollama's `nomic-embed-text`
- Vector storage and similarity search via Chroma
- Local LLM inference via Ollama's `llama3.2`
- Simple CLI chat loop — ask questions until you type `exit`
- Grounded answers only: if the answer isn't in the document, the model says so instead of guessing

## Tech Stack

- **Framework:** LangChain
- **Vector store:** Chroma (in-memory / local, via `langchain_community.vectorstores`)
- **Embeddings:** Ollama — `nomic-embed-text`
- **LLM:** Ollama — `llama3.2`
- **PDF loader:** Unstructured (`UnstructuredPDFLoader`)
- **Language:** Python


## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- The required models pulled:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```

### Installation

```bash
git clone https://github.com/Navoditdev/pdf-rag-chain.git
cd pdf-rag-chain
pip install -r requirements.txt
```

*(If you don't have a `requirements.txt` yet, at minimum you'll need: `langchain`, `langchain-community`, `langchain-ollama`, `langchain-text-splitters`, `chromadb`, `unstructured`)*

### Usage

```bash
python main.py
```

You'll be prompted to enter the path to a PDF file. Once it's loaded, chunked, and embedded, you can start asking questions in the terminal. Type `exit` to quit.

## How It Works

1. **`upload_pdf.py`** — prompts for a PDF path and loads it with `UnstructuredPDFLoader`.
2. **`vector_embeddings.py`** — splits the document into overlapping chunks and embeds them into a local Chroma vector store using `nomic-embed-text`.
3. **`rag_pipeline.py`** — builds a retriever (top-4 nearest chunks), a grounding prompt template, and a LangChain LCEL chain that pipes retrieved context + question through `llama3.2`.
4. **`main.py`** — wires it all together and runs an interactive Q&A loop.

## Test Data

The `test_data/` folder contains sample PDFs for testing the ingestion and retrieval pipeline without needing your own documents:

- **`fellowship_summaries.pdf`** — Original character profiles for the nine members of the Fellowship of the Ring (Frodo, Sam, Merry, Pippin, Gandalf, Aragorn, Boromir, Legolas, Gimli). Mixes structured fields (race, home, role, weapon) with free-text summaries, personality traits, and character arcs — good for testing both precise fact lookups and fuzzier semantic retrieval.


### Suggested test queries

- "What weapon does Aragorn carry?"
- "Which hobbit becomes the group's scout?" *(trick question — Legolas is an elf, not a hobbit; tests whether the model catches false premises rather than confabulating)*
- "Who is a friend of gimli?"

## Project Structure

```
pdf-rag-chain/
├── test_data/
│   ├── fellowship_summaries.pdf
├── main.py
├── upload_pdf.py
├── vector_embeddings.py
├── rag_pipeline.py
├── requirements.txt
└── README.md
```
## Roadmap

- [ ] Multi-PDF ingestion — combine multiple documents into a single retrievable collection
- [ ] Web UI (likely Streamlit or FastAPI + simple frontend) to replace the CLI loop
- [ ] Persist Chroma collection to disk instead of in-memory only
- [ ] Add an evaluation harness for retrieval accuracy
