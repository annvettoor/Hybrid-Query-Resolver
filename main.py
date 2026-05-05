"""
Main Application - CLI interface for the RAG system
Simple and interactive command-line interface
"""

import os
import sys
from query_processor import QueryProcessor
from rag_system import RAGConfig


def print_openai_api_key():
    """Print the OpenAI API key loaded from the environment."""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        print(f"OPENAI_API_KEY loaded: {api_key}")
    else:
        print("OPENAI_API_KEY not found in environment variables")


def print_header():
    """Print application header"""
    print("\n" + "="*70)
    print("RAG-based Query Answering System")
    print("Combines LLM with Document Retrieval for Intelligent Answers")
    print("="*70 + "\n")


def print_instructions():
    """Print usage instructions"""
    print("Instructions:")
    print("- Ask any question (generic or domain-specific)")
    print("- The system will automatically detect if it's domain-specific")
    print("- Domain questions will be answered using your PDF documents")
    print("- Generic questions will be answered using the LLM")
    print("- Type 'quit' or 'exit' to exit")
    print("- Type 'help' for this message again")
    print("- Type 'status' to see system status\n")


def print_status(processor: QueryProcessor):
    """Print system status"""
    has_docs = processor.rag_system.vector_store is not None
    status = "✓ Active" if has_docs else "✗ No documents loaded"
    
    print("\nSystem Status:")
    print(f"- RAG System: {status}")
    print(f"- Vector Store: {'Loaded' if has_docs else 'Not initialized'}")
    print(f"- Embedding Model: {RAGConfig.EMBEDDING_MODEL}")
    print(f"- Chunk Size: {RAGConfig.CHUNK_SIZE}")
    print(f"- Domain Threshold: {RAGConfig.DOMAIN_SPECIFICITY_THRESHOLD}\n")


def format_answer(result: dict) -> str:
    """Format the result for display"""
    output = []
    output.append("\n" + "-"*70)
    output.append(f"Processing Type: {result['processing_type']}")
    output.append(f"Confidence: {result['confidence']}")
    output.append(f"Context Used: {'Yes' if result['context_used'] else 'No'}")
    output.append("-"*70)
    output.append(f"\nAnswer:\n{result['answer']}")
    output.append("\n" + "="*70)
    
    return "\n".join(output)


def main():
    """Main application loop"""
    print_header()
    print_openai_api_key()
    
    try:
        print("Initializing RAG System...")
        processor = QueryProcessor()
        print("✓ System initialized successfully!\n")

    except Exception as e:
        print(f"✗ Error initializing system: {e}")
        print("\nMake sure you have:")
        print("1. Set OPENAI_API_KEY in .env file")
        print("2. Installed all dependencies: pip install -r rag_poc_requirements.txt")
        print("3. Added PDF files to the 'documents' folder (optional)")
        sys.exit(1)
    
    print_instructions()
    
    while True:
        try:
            query = input("\nYou: ").strip()
            
            if not query:
                continue
            
            query_lower = query.lower()
            
            if query_lower in ['quit', 'exit']:
                print("\n✓ Thank you for using RAG Query System. Goodbye!")
                break
            
            elif query_lower == 'help':
                print_instructions()
            
            elif query_lower == 'status':
                print_status(processor)
            
            else:
                # Process the query
                print("\n[Processing your query...]")
                result = processor.process_query_with_details(query)
                print(format_answer(result))
        
        except KeyboardInterrupt:
            print("\n\n✓ Interrupted. Goodbye!")
            break
        
        except Exception as e:
            print(f"\n✗ Error processing query: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()
