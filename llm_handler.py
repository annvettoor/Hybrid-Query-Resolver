"""
LLM Handler for generic and domain-specific queries
Routes queries to appropriate LLM prompts based on context
"""

import os
from langchain_community.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from dotenv import load_dotenv

load_dotenv()


class LLMHandler:
    """Handles LLM interactions for both generic and domain-specific queries"""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", temperature: float = 0.7):
        """
        Initialize LLM Handler
        
        Args:
            model_name: OpenAI model to use
            temperature: Temperature for model responses (0-1)
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=api_key
        )
    
    def answer_generic_query(self, query: str) -> str:
        """
        Answer a generic query using LLM without domain context
        
        Args:
            query: User's question
            
        Returns:
            LLM response
        """
        prompt_template = ChatPromptTemplate.from_template(
            """Answer the following question directly and concisely. 
            This is a general knowledge question not specific to any domain.
            
            Question: {question}
            
            Answer:"""
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt_template)
        response = chain.run(question=query)
        
        return response.strip()
    
    def answer_domain_query(self, query: str, context: str) -> str:
        """
        Answer a domain-specific query using provided context (RAG)
        
        Args:
            query: User's question
            context: Retrieved context from vector store
            
        Returns:
            LLM response based on provided context
        """
        prompt_template = ChatPromptTemplate.from_template(
            """You are a helpful assistant answering questions based on provided documents.
            Use the following context to answer the question. 
            If the answer is not in the context, say so clearly.
            
            Context:
            {context}
            
            Question: {question}
            
            Answer:"""
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt_template)
        response = chain.run(context=context, question=query)
        
        return response.strip()
    
    def classify_query(self, query: str, context: str = "") -> dict:
        """
        Classify if a query needs RAG or generic LLM response
        
        Args:
            query: User's question
            context: Retrieved context (if any)
            
        Returns:
            Dictionary with classification details
        """
        is_domain_query = len(context) > 0 and len(context) > 100
        
        return {
            "query": query,
            "is_domain_specific": is_domain_query,
            "has_context": len(context) > 0,
            "context_length": len(context)
        }
