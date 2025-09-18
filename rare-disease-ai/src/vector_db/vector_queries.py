"""Vector database query module."""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from ..database.vector_client import vector_client
from ..models.knowledge_models import VectorSearchResult
from .embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)


class VectorQueries:
    """Query interface for vector database operations."""
    
    def __init__(self):
        """Initialize vector queries."""
        self.vector_db = vector_client
        self.embedding_generator = EmbeddingGenerator()
        
    def connect(self) -> bool:
        """Connect to vector database."""
        return self.vector_db.connect()
    
    def search_similar_documents(self, query: str, top_k: int = 10, 
                               filter_dict: Optional[Dict[str, Any]] = None) -> List[VectorSearchResult]:
        """Search for documents similar to the query."""
        try:
            # Generate query embedding
            query_embedding = self.embedding_generator.generate_embedding(query)
            if not query_embedding:
                logger.error("Failed to generate query embedding")
                return []
            
            # Search vector database
            results = self.vector_db.search_similar(query_embedding, top_k, filter_dict)
            
            # Set query text for results
            for result in results:
                result.query_text = query
            
            return results
        except Exception as e:
            logger.error(f"Failed to search similar documents: {e}")
            return []
    
    def search_by_disease(self, disease_name: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for documents related to a specific disease."""
        try:
            # Create disease-specific query
            query = f"disease {disease_name} symptoms diagnosis treatment rare genetic"
            
            results = self.search_similar_documents(query, top_k)
            
            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "document_id": result.document.document_id,
                    "title": result.document.title,
                    "content": result.document.content,
                    "source": result.document.source,
                    "document_type": result.document.document_type,
                    "similarity_score": result.similarity_score,
                    "rank": result.rank,
                    "authors": result.document.authors,
                    "publication_date": result.document.publication_date,
                    "url": result.document.url
                })
            
            return formatted_results
        except Exception as e:
            logger.error(f"Failed to search by disease: {e}")
            return []
    
    def search_by_symptoms(self, symptoms: List[str], top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for documents related to specific symptoms."""
        try:
            # Create symptom-specific query
            query = f"symptoms {' '.join(symptoms)} diagnosis rare disease genetic"
            
            results = self.search_similar_documents(query, top_k)
            
            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "document_id": result.document.document_id,
                    "title": result.document.title,
                    "content": result.document.content,
                    "source": result.document.source,
                    "document_type": result.document.document_type,
                    "similarity_score": result.similarity_score,
                    "rank": result.rank,
                    "authors": result.document.authors,
                    "publication_date": result.document.publication_date,
                    "url": result.document.url
                })
            
            return formatted_results
        except Exception as e:
            logger.error(f"Failed to search by symptoms: {e}")
            return []
    
    def search_treatment_options(self, disease_name: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for treatment options for a specific disease."""
        try:
            # Create treatment-specific query
            query = f"treatment therapy medication {disease_name} rare disease management"
            
            results = self.search_similar_documents(query, top_k)
            
            # Filter for treatment-related content
            treatment_results = []
            for result in results:
                content_lower = result.document.content.lower()
                if any(keyword in content_lower for keyword in 
                      ['treatment', 'therapy', 'medication', 'drug', 'intervention', 'management']):
                    treatment_results.append({
                        "document_id": result.document.document_id,
                        "title": result.document.title,
                        "content": result.document.content,
                        "source": result.document.source,
                        "document_type": result.document.document_type,
                        "similarity_score": result.similarity_score,
                        "rank": result.rank,
                        "authors": result.document.authors,
                        "publication_date": result.document.publication_date,
                        "url": result.document.url
                    })
            
            return treatment_results[:top_k]
        except Exception as e:
            logger.error(f"Failed to search treatment options: {e}")
            return []
    
    def search_genetic_causes(self, disease_name: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for genetic causes of a specific disease."""
        try:
            # Create genetics-specific query
            query = f"genetic mutation gene {disease_name} rare disease inheritance"
            
            results = self.search_similar_documents(query, top_k)
            
            # Filter for genetics-related content
            genetics_results = []
            for result in results:
                content_lower = result.document.content.lower()
                if any(keyword in content_lower for keyword in 
                      ['gene', 'mutation', 'genetic', 'inheritance', 'chromosome', 'allele']):
                    genetics_results.append({
                        "document_id": result.document.document_id,
                        "title": result.document.title,
                        "content": result.document.content,
                        "source": result.document.source,
                        "document_type": result.document.document_type,
                        "similarity_score": result.similarity_score,
                        "rank": result.rank,
                        "authors": result.document.authors,
                        "publication_date": result.document.publication_date,
                        "url": result.document.url
                    })
            
            return genetics_results[:top_k]
        except Exception as e:
            logger.error(f"Failed to search genetic causes: {e}")
            return []
    
    def search_diagnostic_criteria(self, disease_name: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for diagnostic criteria for a specific disease."""
        try:
            # Create diagnostic criteria query
            query = f"diagnostic criteria diagnosis {disease_name} rare disease symptoms"
            
            results = self.search_similar_documents(query, top_k)
            
            # Filter for diagnostic criteria content
            criteria_results = []
            for result in results:
                content_lower = result.document.content.lower()
                if any(keyword in content_lower for keyword in 
                      ['criteria', 'diagnosis', 'symptoms', 'signs', 'clinical', 'assessment']):
                    criteria_results.append({
                        "document_id": result.document.document_id,
                        "title": result.document.title,
                        "content": result.document.content,
                        "source": result.document.source,
                        "document_type": result.document.document_type,
                        "similarity_score": result.similarity_score,
                        "rank": result.rank,
                        "authors": result.document.authors,
                        "publication_date": result.document.publication_date,
                        "url": result.document.url
                    })
            
            return criteria_results[:top_k]
        except Exception as e:
            logger.error(f"Failed to search diagnostic criteria: {e}")
            return []
    
    def search_case_studies(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for case studies related to the query."""
        try:
            # Add case study keywords to query
            case_query = f"case study patient {query} rare disease"
            
            results = self.search_similar_documents(case_query, top_k)
            
            # Filter for case study content
            case_results = []
            for result in results:
                if result.document.document_type == "case_study" or \
                   any(keyword in result.document.content.lower() for keyword in 
                       ['case study', 'patient', 'clinical case', 'presentation']):
                    case_results.append({
                        "document_id": result.document.document_id,
                        "title": result.document.title,
                        "content": result.document.content,
                        "source": result.document.source,
                        "document_type": result.document.document_type,
                        "similarity_score": result.similarity_score,
                        "rank": result.rank,
                        "authors": result.document.authors,
                        "publication_date": result.document.publication_date,
                        "url": result.document.url
                    })
            
            return case_results[:top_k]
        except Exception as e:
            logger.error(f"Failed to search case studies: {e}")
            return []
    
    def search_by_document_type(self, query: str, document_type: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for documents of a specific type."""
        try:
            # Create filter for document type
            filter_dict = {"document_type": document_type}
            
            results = self.search_similar_documents(query, top_k, filter_dict)
            
            # Format results
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "document_id": result.document.document_id,
                    "title": result.document.title,
                    "content": result.document.content,
                    "source": result.document.source,
                    "document_type": result.document.document_type,
                    "similarity_score": result.similarity_score,
                    "rank": result.rank,
                    "authors": result.document.authors,
                    "publication_date": result.document.publication_date,
                    "url": result.document.url
                })
            
            return formatted_results
        except Exception as e:
            logger.error(f"Failed to search by document type: {e}")
            return []
    
    def get_document_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific document by its ID."""
        try:
            # This is a simplified implementation
            # In practice, you would query the vector database for the specific document
            query = f"document {document_id}"
            results = self.search_similar_documents(query, 1)
            
            if results:
                result = results[0]
                return {
                    "document_id": result.document.document_id,
                    "title": result.document.title,
                    "content": result.document.content,
                    "source": result.document.source,
                    "document_type": result.document.document_type,
                    "authors": result.document.authors,
                    "publication_date": result.document.publication_date,
                    "url": result.document.url
                }
            
            return None
        except Exception as e:
            logger.error(f"Failed to get document by ID: {e}")
            return None
    
    def get_search_statistics(self) -> Dict[str, Any]:
        """Get statistics about search operations."""
        try:
            db_stats = self.vector_db.get_stats()
            model_info = self.embedding_generator.get_model_info()
            
            return {
                "database_stats": db_stats,
                "model_info": model_info,
                "search_capabilities": [
                    "similarity_search",
                    "disease_search",
                    "symptom_search",
                    "treatment_search",
                    "genetic_search",
                    "diagnostic_criteria_search",
                    "case_study_search",
                    "document_type_filtering"
                ]
            }
        except Exception as e:
            logger.error(f"Failed to get search statistics: {e}")
            return {"error": str(e)}
