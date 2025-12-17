import os
import pymupdf  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Configuration - use absolute path based on project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(BASE_DIR, "data", "raw", "brochureEMSI.pdf")
DB_PATH = os.path.join(BASE_DIR, "data", "vector_db")
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

def load_pdf_with_pages(file_path):
    """Extracts text from PDF using PyMuPDF with page numbers."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    doc = pymupdf.open(file_path)
    pages_content = []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text()
        if text.strip():  # Only add non-empty pages
            pages_content.append({
                "page": page_num,
                "content": text
            })
    return pages_content

def ingest_data():
    print(f"Loading PDF from {PDF_PATH}...")
    pages = load_pdf_with_pages(PDF_PATH)
    print(f"Extracted {len(pages)} pages with content.")
    
    # Show sample of first page
    if pages:
        print("\n=== SAMPLE FROM PAGE 1 ===")
        print(pages[0]["content"][:500])
        print("=== END SAMPLE ===\n")
    
    print("Creating documents with metadata...")
    documents = []
    for page_data in pages:
        doc = Document(
            page_content=page_data["content"],
            metadata={"page": page_data["page"], "source": "brochureEMSI.pdf"}
        )
        documents.append(doc)
    
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    
    # Show first few chunks
    print("\n=== FIRST 3 CHUNKS ===")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i+1} (page {chunk.metadata.get('page', 'N/A')}) ---")
        print(chunk.page_content[:200])
    print("=== END CHUNKS ===\n")
    
    print(f"Initializing Embeddings ({EMBEDDING_MODEL})...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    
    print(f"Creating FAISS Vector Database at {DB_PATH}...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Save the vector store
    os.makedirs(DB_PATH, exist_ok=True)
    vector_store.save_local(DB_PATH)
        
    print(f"\nIngestion complete! {len(chunks)} chunks indexed in FAISS.")

if __name__ == "__main__":
    ingest_data()

