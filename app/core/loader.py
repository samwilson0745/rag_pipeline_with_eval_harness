from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

def load_pdfs(folder: str) -> list[Document]:
    docs = []
    for pdf_path in Path(folder).glob("*.pdf"):
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = pdf_path.name
        docs.extend(pages)
        print(f"Loaded {len(pages)} pages from {pdf_path.name}")
    return docs