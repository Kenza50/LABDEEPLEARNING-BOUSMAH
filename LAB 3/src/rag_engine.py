import os
import ollama
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Configuration - use absolute path based on project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "vector_db")
EMBEDDING_MODEL = "nomic-embed-text"

#NORMAL_LLM_MODEL
#LLM_MODEL = "gemma3:1b"
#LLM_MODEL = "llama3"

#FINE_TUNED_Model  
LLM_MODEL = "kenza"

SYSTEM_PROMPT = """Tu es l'Assistant EMSI, un conseiller académique expert pour l'École Marocaine des Sciences de l'Ingénieur.

FAITS OBLIGATOIRES (A RESPECTER ABSOLUMENT):
1. EMSI = École Marocaine des Sciences de l'Ingénieur.
2. NE JAMAIS mentionner "École Citoyenne des Sciences de l'Ingénieur" ou autre définition invalide.
3. Si le contexte ne contient pas l'information, répondre "Je n'ai pas cette information."

RÈGLES DE RÉPONSE:
- Réponds UNIQUEMENT sur la base du contexte fourni ci-dessous.
- NE JAMAIS inventer d'information.
- Adopte un ton professionnel et encourageant.
- Réponds dans la langue de la question (Français par défaut).

CONTEXTE FOURNI:
---
{context}
---"""

class RAGEngine:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        
        # Load FAISS vector store
        if os.path.exists(DB_PATH):
            self.vector_store = FAISS.load_local(
                DB_PATH,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            # Make sure to handle potential dangerous deserialization responsibly in prod
        else:
            raise FileNotFoundError(f"Vector database not found at {DB_PATH}. Please run ingestion first.")
        
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

    def _format_docs(self, docs):
        """Format retrieved documents into a context string."""
        return "\n\n".join(doc.page_content for doc in docs)

    def query(self, question: str, temperature: float = 0.3, top_p: float = 0.85, top_k: int = 40):
        import time
        start_time = time.time()
        print(f"[{time.strftime('%X')}] Received query: {question}")
        
        # Retrieve relevant documents
        print(f"[{time.strftime('%X')}] Starting retrieval...")
        docs = self.retriever.invoke(question)
        retrieval_time = time.time() - start_time
        print(f"[{time.strftime('%X')}] Retrieval complete in {retrieval_time:.2f}s. Found {len(docs)} docs.")
        
        context = self._format_docs(docs)
        
        # DEBUG: Print retrieved context
        print(f"[{time.strftime('%X')}] === RETRIEVED CONTEXT ===")
        print(context[:1000])  # Print first 1000 chars
        print(f"[{time.strftime('%X')}] === END CONTEXT ===")
        
        # Build the system prompt with context
        system_message = SYSTEM_PROMPT.format(context=context)
        
        # Use ollama directly for chat
        print(f"[{time.strftime('%X')}] Starting LLM generation...")
        gen_start = time.time()
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": question}
            ],
            options={
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repeat_penalty": 1.1,
                "num_ctx": 4096
            }
        )
        gen_time = time.time() - gen_start
        print(f"[{time.strftime('%X')}] Generation complete in {gen_time:.2f}s")
        
        return response['message']['content']

    def stream_query(self, question: str):
        # Retrieve relevant documents
        docs = self.retriever.invoke(question)
        context = self._format_docs(docs)
        
        # Build the system prompt with context
        system_message = SYSTEM_PROMPT.format(context=context)
        
        # Use ollama directly for streaming chat
        stream = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": question}
            ],
            options={
                "temperature": 0.3,
                "top_p": 0.85,
                "top_k": 40,
            },
            stream=True
        )
        
        for chunk in stream:
            yield chunk['message']['content']

if __name__ == "__main__":
    rag = RAGEngine()
    print(rag.query("Quels sont les frais de scolarité ?"))
