"""Vector database client for semantic search operations."""

import logging
import time
from typing import List, Dict, Any, Optional
from datetime import datetime

from ..config import settings
from ..models.knowledge_models import VectorDocument, VectorSearchResult

logger = logging.getLogger(__name__)

# Try to import Pinecone, fall back to Weaviate if not available
try:
    import pinecone
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False

try:
    import weaviate
    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False


class VectorClient:
    """Vector database client for semantic search operations."""
    
    def __init__(self):
        """Initialize vector client."""
        self.client_type = None
        self.client = None
        self.index_name = settings.pinecone_index_name
        
        # Try Pinecone first, then Weaviate
        if PINECONE_AVAILABLE and settings.pinecone_api_key:
            self._init_pinecone()
        elif WEAVIATE_AVAILABLE:
            self._init_weaviate()
        else:
            logger.warning("No vector database client available. Install pinecone-client or weaviate-client.")
    
    def _init_pinecone(self):
        """Initialize Pinecone client."""
        try:
            pinecone.init(
                api_key=settings.pinecone_api_key,
                environment=settings.pinecone_environment
            )
            self.client = pinecone.Index(self.index_name)
            self.client_type = "pinecone"
            logger.info("Successfully initialized Pinecone client")
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {e}")
            self.client = None
    
    def _init_weaviate(self):
        """Initialize Weaviate client."""
        try:
            self.client = weaviate.Client(
                url=settings.weaviate_url,
                api_key=settings.weaviate_api_key
            )
            self.client_type = "weaviate"
            logger.info("Successfully initialized Weaviate client")
        except Exception as e:
            logger.error(f"Failed to initialize Weaviate: {e}")
            self.client = None
    
    def connect(self) -> bool:
        """Connect to vector database."""
        if self.client_type == "pinecone":
            return self._connect_pinecone()
        elif self.client_type == "weaviate":
            return self._connect_weaviate()
        else:
            logger.error("No vector database client initialized")
            return False
    
    def _connect_pinecone(self) -> bool:
        """Connect to Pinecone."""
        try:
            if self.client:
                # Test connection
                stats = self.client.describe_index_stats()
                logger.info(f"Connected to Pinecone index: {self.index_name}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to connect to Pinecone: {e}")
            return False
    
    def _connect_weaviate(self) -> bool:
        """Connect to Weaviate."""
        try:
            if self.client:
                # Test connection
                self.client.schema.get()
                logger.info("Connected to Weaviate")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to connect to Weaviate: {e}")
            return False
    
    def create_index(self, dimension: int = 384, metric: str = "cosine") -> bool:
        """Create vector index."""
        if self.client_type == "pinecone":
            return self._create_pinecone_index(dimension, metric)
        elif self.client_type == "weaviate":
            return self._create_weaviate_index(dimension, metric)
        else:
            logger.error("No vector database client available")
            return False
    
    def _create_pinecone_index(self, dimension: int, metric: str) -> bool:
        """Create Pinecone index."""
        try:
            if self.index_name not in pinecone.list_indexes():
                pinecone.create_index(
                    name=self.index_name,
                    dimension=dimension,
                    metric=metric
                )
                logger.info(f"Created Pinecone index: {self.index_name}")
            else:
                logger.info(f"Pinecone index {self.index_name} already exists")
            return True
        except Exception as e:
            logger.error(f"Failed to create Pinecone index: {e}")
            return False
    
    def _create_weaviate_index(self, dimension: int, metric: str) -> bool:
        """Create Weaviate schema."""
        try:
            schema = {
                "classes": [{
                    "class": "Document",
                    "description": "Medical documents for semantic search",
                    "vectorizer": "text2vec-transformers",
                    "moduleConfig": {
                        "text2vec-transformers": {
                            "vectorizeClassName": False
                        }
                    },
                    "properties": [
                        {
                            "name": "content",
                            "dataType": ["text"],
                            "description": "Document content"
                        },
                        {
                            "name": "title",
                            "dataType": ["string"],
                            "description": "Document title"
                        },
                        {
                            "name": "source",
                            "dataType": ["string"],
                            "description": "Document source"
                        },
                        {
                            "name": "document_type",
                            "dataType": ["string"],
                            "description": "Type of document"
                        }
                    ]
                }]
            }
            
            self.client.schema.create(schema)
            logger.info("Created Weaviate schema")
            return True
        except Exception as e:
            logger.error(f"Failed to create Weaviate schema: {e}")
            return False
    
    def insert_document(self, document: VectorDocument, embedding: List[float]) -> bool:
        """Insert a document with its embedding."""
        if self.client_type == "pinecone":
            return self._insert_pinecone_document(document, embedding)
        elif self.client_type == "weaviate":
            return self._insert_weaviate_document(document, embedding)
        else:
            logger.error("No vector database client available")
            return False
    
    def _insert_pinecone_document(self, document: VectorDocument, embedding: List[float]) -> bool:
        """Insert document into Pinecone."""
        try:
            metadata = {
                "content": document.content,
                "title": document.title or "",
                "source": document.source,
                "document_type": document.document_type,
                "authors": ",".join(document.authors) if document.authors else "",
                "publication_date": document.publication_date.isoformat() if document.publication_date else "",
                "url": document.url or ""
            }
            
            self.client.upsert([(document.document_id, embedding, metadata)])
            logger.debug(f"Inserted document {document.document_id} into Pinecone")
            return True
        except Exception as e:
            logger.error(f"Failed to insert document into Pinecone: {e}")
            return False
    
    def _insert_weaviate_document(self, document: VectorDocument, embedding: List[float]) -> bool:
        """Insert document into Weaviate."""
        try:
            data_object = {
                "content": document.content,
                "title": document.title or "",
                "source": document.source,
                "document_type": document.document_type,
                "authors": document.authors,
                "publication_date": document.publication_date.isoformat() if document.publication_date else None,
                "url": document.url or ""
            }
            
            self.client.data_object.create(
                data_object=data_object,
                class_name="Document",
                vector=embedding
            )
            logger.debug(f"Inserted document {document.document_id} into Weaviate")
            return True
        except Exception as e:
            logger.error(f"Failed to insert document into Weaviate: {e}")
            return False
    
    def search_similar(self, query_embedding: List[float], top_k: int = 10, 
                      filter_dict: Optional[Dict[str, Any]] = None) -> List[VectorSearchResult]:
        """Search for similar documents."""
        if self.client_type == "pinecone":
            return self._search_pinecone(query_embedding, top_k, filter_dict)
        elif self.client_type == "weaviate":
            return self._search_weaviate(query_embedding, top_k, filter_dict)
        else:
            logger.error("No vector database client available")
            return []
    
    def _search_pinecone(self, query_embedding: List[float], top_k: int, 
                        filter_dict: Optional[Dict[str, Any]]) -> List[VectorSearchResult]:
        """Search Pinecone for similar documents."""
        try:
            start_time = time.time()
            
            query_response = self.client.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict
            )
            
            search_time = time.time() - start_time
            results = []
            
            for i, match in enumerate(query_response.matches):
                document = VectorDocument(
                    document_id=match.id,
                    content=match.metadata.get("content", ""),
                    title=match.metadata.get("title"),
                    source=match.metadata.get("source", ""),
                    document_type=match.metadata.get("document_type", ""),
                    authors=match.metadata.get("authors", "").split(",") if match.metadata.get("authors") else [],
                    publication_date=datetime.fromisoformat(match.metadata.get("publication_date", "")) 
                                   if match.metadata.get("publication_date") else None,
                    url=match.metadata.get("url")
                )
                
                result = VectorSearchResult(
                    result_id=f"pinecone_{match.id}_{i}",
                    document=document,
                    similarity_score=match.score,
                    rank=i + 1,
                    query_text="",  # Will be set by caller
                    search_time=search_time
                )
                results.append(result)
            
            return results
        except Exception as e:
            logger.error(f"Failed to search Pinecone: {e}")
            return []
    
    def _search_weaviate(self, query_embedding: List[float], top_k: int, 
                        filter_dict: Optional[Dict[str, Any]]) -> List[VectorSearchResult]:
        """Search Weaviate for similar documents."""
        try:
            start_time = time.time()
            
            query = self.client.query.get("Document", ["content", "title", "source", "document_type"])
            query = query.with_near_vector({"vector": query_embedding})
            query = query.with_limit(top_k)
            
            if filter_dict:
                where_filter = {
                    "path": list(filter_dict.keys())[0],
                    "operator": "Equal",
                    "valueString": list(filter_dict.values())[0]
                }
                query = query.with_where(where_filter)
            
            result = query.do()
            search_time = time.time() - start_time
            
            results = []
            if "data" in result and "Get" in result["data"] and "Document" in result["data"]["Get"]:
                documents = result["data"]["Get"]["Document"]
                
                for i, doc in enumerate(documents):
                    document = VectorDocument(
                        document_id=f"weaviate_{i}",
                        content=doc.get("content", ""),
                        title=doc.get("title"),
                        source=doc.get("source", ""),
                        document_type=doc.get("document_type", ""),
                        authors=doc.get("authors", []),
                        publication_date=datetime.fromisoformat(doc.get("publication_date", "")) 
                                       if doc.get("publication_date") else None,
                        url=doc.get("url")
                    )
                    
                    result = VectorSearchResult(
                        result_id=f"weaviate_{i}",
                        document=document,
                        similarity_score=0.8,  # Weaviate doesn't return scores in this query
                        rank=i + 1,
                        query_text="",  # Will be set by caller
                        search_time=search_time
                    )
                    results.append(result)
            
            return results
        except Exception as e:
            logger.error(f"Failed to search Weaviate: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        if self.client_type == "pinecone":
            return self._get_pinecone_stats()
        elif self.client_type == "weaviate":
            return self._get_weaviate_stats()
        else:
            return {"error": "No vector database client available"}
    
    def _get_pinecone_stats(self) -> Dict[str, Any]:
        """Get Pinecone statistics."""
        try:
            stats = self.client.describe_index_stats()
            return {
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "index_fullness": stats.index_fullness,
                "namespaces": stats.namespaces
            }
        except Exception as e:
            logger.error(f"Failed to get Pinecone stats: {e}")
            return {"error": str(e)}
    
    def _get_weaviate_stats(self) -> Dict[str, Any]:
        """Get Weaviate statistics."""
        try:
            schema = self.client.schema.get()
            return {
                "classes": len(schema.get("classes", [])),
                "schema": schema
            }
        except Exception as e:
            logger.error(f"Failed to get Weaviate stats: {e}")
            return {"error": str(e)}


# Global vector client instance
vector_client = VectorClient()
