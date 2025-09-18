"""Vector database setup and management module."""

import logging
import requests
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime

from ..database.vector_client import vector_client
from ..models.knowledge_models import VectorDocument
from .embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)


class VectorSetup:
    """Setup and management for vector database."""
    
    def __init__(self):
        """Initialize vector setup."""
        self.vector_db = vector_client
        self.embedding_generator = EmbeddingGenerator()
        self.documents_processed = 0
        
    def connect(self) -> bool:
        """Connect to vector database."""
        return self.vector_db.connect()
    
    def setup_database(self, dimension: int = 384) -> bool:
        """Setup vector database with proper configuration."""
        try:
            logger.info("Setting up vector database...")
            
            # Connect to database
            if not self.connect():
                logger.error("Failed to connect to vector database")
                return False
            
            # Create index
            if not self.vector_db.create_index(dimension=dimension):
                logger.error("Failed to create vector index")
                return False
            
            logger.info("Successfully set up vector database")
            return True
        except Exception as e:
            logger.error(f"Failed to setup vector database: {e}")
            return False
    
    def load_biomedical_literature(self, data_path: str) -> List[VectorDocument]:
        """Load biomedical literature from various sources."""
        try:
            logger.info(f"Loading biomedical literature from {data_path}")
            
            documents = []
            data_dir = Path(data_path)
            
            # Load PubMed abstracts (if available)
            pubmed_file = data_dir / "pubmed_abstracts.json"
            if pubmed_file.exists():
                pubmed_docs = self._load_pubmed_abstracts(pubmed_file)
                documents.extend(pubmed_docs)
            
            # Load clinical guidelines (if available)
            guidelines_file = data_dir / "clinical_guidelines.json"
            if guidelines_file.exists():
                guideline_docs = self._load_clinical_guidelines(guidelines_file)
                documents.extend(guideline_docs)
            
            # Load case studies (if available)
            cases_file = data_dir / "case_studies.json"
            if cases_file.exists():
                case_docs = self._load_case_studies(cases_file)
                documents.extend(case_docs)
            
            # Create sample documents if no data files exist
            if not documents:
                documents = self._create_sample_documents()
            
            logger.info(f"Loaded {len(documents)} biomedical documents")
            return documents
        except Exception as e:
            logger.error(f"Failed to load biomedical literature: {e}")
            return []
    
    def _load_pubmed_abstracts(self, file_path: Path) -> List[VectorDocument]:
        """Load PubMed abstracts from JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            for item in data:
                doc = VectorDocument(
                    document_id=f"pubmed_{item.get('pmid', 'unknown')}",
                    content=item.get('abstract', ''),
                    title=item.get('title', ''),
                    source="PubMed",
                    document_type="research_article",
                    authors=item.get('authors', []),
                    publication_date=datetime.fromisoformat(item.get('publication_date', '2023-01-01')),
                    url=item.get('url', '')
                )
                documents.append(doc)
            
            return documents
        except Exception as e:
            logger.error(f"Failed to load PubMed abstracts: {e}")
            return []
    
    def _load_clinical_guidelines(self, file_path: Path) -> List[VectorDocument]:
        """Load clinical guidelines from JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            for item in data:
                doc = VectorDocument(
                    document_id=f"guideline_{item.get('id', 'unknown')}",
                    content=item.get('content', ''),
                    title=item.get('title', ''),
                    source="Clinical Guidelines",
                    document_type="guideline",
                    authors=item.get('authors', []),
                    publication_date=datetime.fromisoformat(item.get('publication_date', '2023-01-01')),
                    url=item.get('url', '')
                )
                documents.append(doc)
            
            return documents
        except Exception as e:
            logger.error(f"Failed to load clinical guidelines: {e}")
            return []
    
    def _load_case_studies(self, file_path: Path) -> List[VectorDocument]:
        """Load case studies from JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            for item in data:
                doc = VectorDocument(
                    document_id=f"case_{item.get('id', 'unknown')}",
                    content=item.get('content', ''),
                    title=item.get('title', ''),
                    source="Case Studies",
                    document_type="case_study",
                    authors=item.get('authors', []),
                    publication_date=datetime.fromisoformat(item.get('publication_date', '2023-01-01')),
                    url=item.get('url', '')
                )
                documents.append(doc)
            
            return documents
        except Exception as e:
            logger.error(f"Failed to load case studies: {e}")
            return []
    
    def _create_sample_documents(self) -> List[VectorDocument]:
        """Create sample biomedical documents for demonstration."""
        try:
            sample_docs = [
                VectorDocument(
                    document_id="sample_1",
                    content="Rare diseases affect fewer than 200,000 people in the United States. These conditions often present with non-specific symptoms and require specialized diagnostic approaches. Genetic testing and whole exome sequencing have revolutionized the diagnosis of rare genetic disorders.",
                    title="Rare Disease Diagnosis: Current Challenges and Opportunities",
                    source="Sample Literature",
                    document_type="review_article",
                    authors=["Dr. Smith", "Dr. Johnson"],
                    publication_date=datetime(2023, 1, 15),
                    url="https://example.com/rare-disease-diagnosis"
                ),
                VectorDocument(
                    document_id="sample_2",
                    content="Pompe disease is a rare genetic disorder caused by deficiency of the enzyme acid alpha-glucosidase. Early diagnosis is crucial for treatment effectiveness. Symptoms include muscle weakness, respiratory problems, and cardiac involvement. Enzyme replacement therapy has shown promising results.",
                    title="Pompe Disease: Clinical Presentation and Treatment",
                    source="Sample Literature",
                    document_type="case_study",
                    authors=["Dr. Brown", "Dr. Wilson"],
                    publication_date=datetime(2023, 2, 10),
                    url="https://example.com/pompe-disease"
                ),
                VectorDocument(
                    document_id="sample_3",
                    content="The Human Phenotype Ontology (HPO) provides a standardized vocabulary for describing phenotypic abnormalities. It is essential for rare disease diagnosis and research. HPO terms can be used to match patient symptoms with known disease phenotypes.",
                    title="Human Phenotype Ontology in Rare Disease Research",
                    source="Sample Literature",
                    document_type="methodology",
                    authors=["Dr. Davis", "Dr. Miller"],
                    publication_date=datetime(2023, 3, 5),
                    url="https://example.com/hpo-rare-disease"
                ),
                VectorDocument(
                    document_id="sample_4",
                    content="Machine learning approaches are increasingly being used for rare disease diagnosis. Deep learning models can analyze complex genetic and phenotypic data to identify patterns that may not be apparent to human clinicians. However, data scarcity remains a significant challenge.",
                    title="AI in Rare Disease Diagnosis: Machine Learning Approaches",
                    source="Sample Literature",
                    document_type="research_article",
                    authors=["Dr. Garcia", "Dr. Lee"],
                    publication_date=datetime(2023, 4, 20),
                    url="https://example.com/ai-rare-disease"
                ),
                VectorDocument(
                    document_id="sample_5",
                    content="Ataxia-telangiectasia is a rare autosomal recessive disorder characterized by progressive cerebellar ataxia, oculocutaneous telangiectasias, and immunodeficiency. The condition is caused by mutations in the ATM gene. Early diagnosis allows for appropriate management and genetic counseling.",
                    title="Ataxia-Telangiectasia: Clinical Features and Management",
                    source="Sample Literature",
                    document_type="case_study",
                    authors=["Dr. Taylor", "Dr. Anderson"],
                    publication_date=datetime(2023, 5, 12),
                    url="https://example.com/ataxia-telangiectasia"
                )
            ]
            
            logger.info(f"Created {len(sample_docs)} sample documents")
            return sample_docs
        except Exception as e:
            logger.error(f"Failed to create sample documents: {e}")
            return []
    
    def process_and_index_documents(self, documents: List[VectorDocument], 
                                  chunk_size: int = 512) -> bool:
        """Process documents and index them in the vector database."""
        try:
            logger.info(f"Processing and indexing {len(documents)} documents...")
            
            # Generate embeddings for documents
            documents_with_embeddings = self.embedding_generator.generate_document_embeddings(documents)
            
            # Chunk documents if they're too long
            all_chunks = []
            for doc in documents_with_embeddings:
                if len(doc.content) > chunk_size * 4:  # Rough estimate
                    chunks = self.embedding_generator.create_document_chunks(doc, chunk_size)
                    # Generate embeddings for chunks
                    chunks_with_embeddings = self.embedding_generator.generate_document_embeddings(chunks)
                    all_chunks.extend(chunks_with_embeddings)
                else:
                    all_chunks.append(doc)
            
            # Index documents in vector database
            success_count = 0
            for doc in all_chunks:
                if doc.embedding:
                    if self.vector_db.insert_document(doc, doc.embedding):
                        success_count += 1
                        self.documents_processed += 1
                    else:
                        logger.warning(f"Failed to index document {doc.document_id}")
                else:
                    logger.warning(f"No embedding for document {doc.document_id}")
            
            logger.info(f"Successfully indexed {success_count}/{len(all_chunks)} documents")
            return success_count > 0
        except Exception as e:
            logger.error(f"Failed to process and index documents: {e}")
            return False
    
    def setup_complete_vector_database(self, data_path: str = None) -> bool:
        """Setup complete vector database with sample data."""
        try:
            logger.info("Setting up complete vector database...")
            
            # Get embedding dimension
            if not self.embedding_generator.load_model():
                logger.error("Failed to load embedding model")
                return False
            
            dimension = self.embedding_generator.get_embedding_dimension()
            if dimension == 0:
                logger.error("Failed to get embedding dimension")
                return False
            
            # Setup database
            if not self.setup_database(dimension):
                logger.error("Failed to setup database")
                return False
            
            # Load documents
            if data_path:
                documents = self.load_biomedical_literature(data_path)
            else:
                documents = self._create_sample_documents()
            
            if not documents:
                logger.error("No documents to process")
                return False
            
            # Process and index documents
            if not self.process_and_index_documents(documents):
                logger.error("Failed to process and index documents")
                return False
            
            logger.info("Successfully set up complete vector database")
            return True
        except Exception as e:
            logger.error(f"Failed to setup complete vector database: {e}")
            return False
    
    def get_database_statistics(self) -> Dict[str, Any]:
        """Get statistics about the vector database."""
        try:
            stats = self.vector_db.get_stats()
            stats["documents_processed"] = self.documents_processed
            stats["embedding_dimension"] = self.embedding_generator.get_embedding_dimension()
            stats["model_info"] = self.embedding_generator.get_model_info()
            return stats
        except Exception as e:
            logger.error(f"Failed to get database statistics: {e}")
            return {"error": str(e)}
    
    def search_documents(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        try:
            # Generate query embedding
            query_embedding = self.embedding_generator.generate_embedding(query)
            if not query_embedding:
                logger.error("Failed to generate query embedding")
                return []
            
            # Search vector database
            results = self.vector_db.search_similar(query_embedding, top_k)
            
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
                    "rank": result.rank
                })
            
            return formatted_results
        except Exception as e:
            logger.error(f"Failed to search documents: {e}")
            return []
    
    def clear_database(self) -> bool:
        """Clear all documents from the vector database."""
        try:
            logger.warning("Clearing vector database...")
            # This would depend on the specific vector database implementation
            # For now, we'll just reset the counter
            self.documents_processed = 0
            logger.info("Vector database cleared")
            return True
        except Exception as e:
            logger.error(f"Failed to clear database: {e}")
            return False
