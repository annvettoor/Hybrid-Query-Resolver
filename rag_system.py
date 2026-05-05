"""
RAG System Configuration and Setup
Handles PDF loading, embedding, and vector store creation
"""

import os
from pathlib import Path
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class RAGConfig:
    """Configuration for RAG system"""
    
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    EMBEDDING_MODEL = "text-embedding-3-small"
    VECTOR_STORE_PATH = "vector_store"
    PDF_FOLDER = "documents"
    
    # Generic query detection threshold
    # If semantic similarity is below this, treat as generic query
    DOMAIN_SPECIFICITY_THRESHOLD = 0.15


class RAGSystem:
    """Core RAG (Retrieval-Augmented Generation) System"""
    
    def __init__(self):
        self.embeddings = self._init_embeddings()
        self.vector_store = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAGConfig.CHUNK_SIZE,
            chunk_overlap=RAGConfig.CHUNK_OVERLAP
        )
    
    def _init_embeddings(self):
        """Initialize embeddings model"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        return OpenAIEmbeddings(
            model=RAGConfig.EMBEDDING_MODEL,
            openai_api_key=api_key
        )
    
    def load_pdfs(self, pdf_folder: str = RAGConfig.PDF_FOLDER) -> List:
        """Load all PDF and TXT files from a folder"""
        documents = []
        pdf_path = Path(pdf_folder)
        
        if not pdf_path.exists():
            print(f"Creating documents folder at {pdf_folder}")
            pdf_path.mkdir(exist_ok=True)
            return documents
        
        # Load all PDF files
        for pdf_file in pdf_path.glob("*.pdf"):
            print(f"Loading PDF: {pdf_file.name}")
            loader = PyPDFLoader(str(pdf_file))
            documents.extend(loader.load())
        
        # Load all TXT files
        for txt_file in pdf_path.glob("*.txt"):
            print(f"Loading TXT: {txt_file.name}")
            with open(txt_file, 'r', encoding='utf-8') as f:
                content = f.read()
                doc = Document(page_content=content, metadata={"source": txt_file.name})
                documents.append(doc)
        
        return documents
    
    def create_vector_store(self, pdf_folder: str = RAGConfig.PDF_FOLDER, force_reload: bool = False):
        """
        Create or load FAISS vector store from PDFs
        
        Args:
            pdf_folder: Folder containing PDF files
            force_reload: If True, recreate vector store from PDFs
        """
        vector_store_path = RAGConfig.VECTOR_STORE_PATH
        
        # Try to load existing vector store if not forcing reload
        if not force_reload and os.path.exists(vector_store_path):
            print(f"Loading existing vector store from {vector_store_path}")
            self.vector_store = FAISS.load_local(
                vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            return
        
        # Load PDFs and create vector store
        documents = self.load_pdfs(pdf_folder)
        
        if not documents:
            print(f"No PDF files found in {pdf_folder}")
            self.vector_store = None
            return
        
        print(f"Creating vector store from {len(documents)} documents...")
        
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} text chunks")
        
        # Create FAISS vector store
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # Save vector store
        self.vector_store.save_local(vector_store_path)
        print(f"Vector store saved to {vector_store_path}")
    
    def retrieve_context(self, query: str, k: int = 3) -> tuple[List, List[float]]:
        """
        Retrieve relevant documents from vector store
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Tuple of (documents, similarity_scores)
        """
        if self.vector_store is None:
            return [], []
        
        # Search with similarity scores
        results = self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        
        documents = [doc for doc, _ in results]
        scores = [score for _, score in results]
        
        return documents, scores
    
    def is_domain_specific(self, query: str, k: int = 3) -> bool:
        """
        Determine if query is domain-specific or generic
        
        Args:
            query: User query
            k: Number of documents to check
            
        Returns:
            True if query appears to be domain-specific, False otherwise
        """
        if self.vector_store is None:
            return False
        
        _, scores = self.retrieve_context(query, k=k)
        
        if not scores:
            return False
        
        # If best match is above threshold, consider it domain-specific
        best_score = max(scores)  # Higher is better with relevance scores
        
        # Debug: print scores to see what's being returned
        print(f"[DEBUG] Query: {query}")
        print(f"[DEBUG] Similarity scores: {scores}")
        print(f"[DEBUG] Best score: {best_score}, Threshold: {RAGConfig.DOMAIN_SPECIFICITY_THRESHOLD}")
        
        return best_score >= RAGConfig.DOMAIN_SPECIFICITY_THRESHOLD
    
    def get_context_for_query(self, query: str, k: int = 3) -> str:
        """
        Get formatted context string for a query
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Formatted context string
        """
        documents, scores = self.retrieve_context(query, k=k)
        
        if not documents:
            return ""
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Document {i}]\n{doc.page_content}\n")
        
        return "\n".join(context_parts)
