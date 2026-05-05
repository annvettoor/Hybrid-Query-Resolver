"""
Query Processor - Main application logic
Routes queries to RAG or Generic LLM based on content analysis
"""

from typing import Tuple
from rag_system import RAGSystem
from llm_handler import LLMHandler


class QueryProcessor:
    """Processes queries and routes to appropriate handler"""
    
    def __init__(self):
        """Initialize RAG system and LLM handler"""
        print("Initializing RAG System...")
        self.rag_system = RAGSystem()
        self.rag_system.create_vector_store()
        
        print("Initializing LLM Handler...")
        self.llm_handler = LLMHandler()
    
    def process_query(self, query: str, verbose: bool = False) -> Tuple[str, dict]:
        """
        Process a user query and route to appropriate handler
        
        Args:
            query: User's question
            verbose: If True, print processing details
            
        Returns:
            Tuple of (answer, metadata) where metadata contains routing info
        """
        metadata = {
            "query": query,
            "processing_type": None,
            "confidence": None
        }
        
        # Check if query is domain-specific using RAG similarity
        is_domain_specific = self.rag_system.is_domain_specific(query)
        
        if is_domain_specific and self.rag_system.vector_store is not None:
            # Route to RAG
            if verbose:
                print(f"\n[PROCESSING] Domain-specific query detected")
                print(f"[ROUTING] Using RAG (Retrieval-Augmented Generation)")
            
            # Retrieve context
            context = self.rag_system.get_context_for_query(query)
            
            if verbose:
                print(f"[CONTEXT] Retrieved {len(context)} characters of context")
            
            # Get answer using context
            answer = self.llm_handler.answer_domain_query(query, context)
            
            metadata["processing_type"] = "RAG (Domain-Specific)"
            metadata["confidence"] = "High"
            metadata["context_used"] = True
            
        else:
            # Route to generic LLM
            if verbose:
                print(f"\n[PROCESSING] Generic query detected")
                print(f"[ROUTING] Using Generic LLM")
            
            # Get answer without context
            answer = self.llm_handler.answer_generic_query(query)
            
            metadata["processing_type"] = "Generic LLM"
            metadata["confidence"] = "Medium"
            metadata["context_used"] = False
        
        if verbose:
            print(f"[ANSWER] Generated response\n")
        
        return answer, metadata
    
    def process_query_with_details(self, query: str) -> dict:
        """
        Process query and return detailed information about the processing
        
        Args:
            query: User's question
            
        Returns:
            Dictionary with query, answer, and processing metadata
        """
        answer, metadata = self.process_query(query, verbose=True)
        
        result = {
            "query": query,
            "answer": answer,
            "processing_type": metadata["processing_type"],
            "confidence": metadata["confidence"],
            "context_used": metadata["context_used"]
        }
        
        return result
