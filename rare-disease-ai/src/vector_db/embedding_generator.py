"""Embedding generation module for vector database."""

import logging
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

from ..config import settings
from ..models.knowledge_models import VectorDocument

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generator for creating embeddings from text documents."""
    
    def __init__(self, model_name: str = None):
        """Initialize embedding generator."""
        self.model_name = model_name or settings.embedding_model_name
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self) -> bool:
        """Load the embedding model."""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            
            # Try SentenceTransformers first (preferred for most use cases)
            try:
                self.model = SentenceTransformer(self.model_name)
                logger.info(f"Successfully loaded SentenceTransformer model: {self.model_name}")
                return True
            except Exception as e:
                logger.warning(f"Failed to load as SentenceTransformer: {e}")
            
            # Fallback to Hugging Face transformers
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModel.from_pretrained(self.model_name)
                self.model.to(self.device)
                logger.info(f"Successfully loaded Hugging Face model: {self.model_name}")
                return True
            except Exception as e:
                logger.error(f"Failed to load Hugging Face model: {e}")
                return False
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            return False
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load embedding model")
        
        try:
            if hasattr(self.model, 'encode'):
                # SentenceTransformers model
                embedding = self.model.encode(text, convert_to_tensor=False)
                return embedding.tolist()
            else:
                # Hugging Face transformers model
                return self._generate_hf_embedding(text)
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return []
    
    def _generate_hf_embedding(self, text: str) -> List[float]:
        """Generate embedding using Hugging Face transformers."""
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding=True, 
                max_length=512
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use mean pooling of last hidden states
                embeddings = outputs.last_hidden_state.mean(dim=1)
                # Normalize embeddings
                embeddings = F.normalize(embeddings, p=2, dim=1)
            
            return embeddings.cpu().numpy().flatten().tolist()
        except Exception as e:
            logger.error(f"Failed to generate HF embedding: {e}")
            return []
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate embeddings for a batch of texts."""
        if not self.model:
            if not self.load_model():
                raise RuntimeError("Failed to load embedding model")
        
        try:
            if hasattr(self.model, 'encode'):
                # SentenceTransformers model
                embeddings = self.model.encode(
                    texts, 
                    batch_size=batch_size,
                    convert_to_tensor=False,
                    show_progress_bar=True
                )
                return embeddings.tolist()
            else:
                # Hugging Face transformers model
                return self._generate_hf_embeddings_batch(texts, batch_size)
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            return []
    
    def _generate_hf_embeddings_batch(self, texts: List[str], batch_size: int) -> List[List[float]]:
        """Generate embeddings for a batch using Hugging Face transformers."""
        try:
            embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize batch
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=512
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Generate embeddings
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    # Use mean pooling of last hidden states
                    batch_embeddings = outputs.last_hidden_state.mean(dim=1)
                    # Normalize embeddings
                    batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)
                
                embeddings.extend(batch_embeddings.cpu().numpy().tolist())
                
                if (i // batch_size + 1) % 10 == 0:
                    logger.info(f"Processed {i + len(batch_texts)}/{len(texts)} texts")
            
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate HF batch embeddings: {e}")
            return []
    
    def generate_document_embeddings(self, documents: List[VectorDocument]) -> List[VectorDocument]:
        """Generate embeddings for a list of documents."""
        try:
            logger.info(f"Generating embeddings for {len(documents)} documents...")
            
            # Extract texts
            texts = [doc.content for doc in documents]
            
            # Generate embeddings
            embeddings = self.generate_embeddings_batch(texts)
            
            # Update documents with embeddings
            for doc, embedding in zip(documents, embeddings):
                doc.embedding = embedding
            
            logger.info(f"Successfully generated embeddings for {len(documents)} documents")
            return documents
        except Exception as e:
            logger.error(f"Failed to generate document embeddings: {e}")
            return documents
    
    def chunk_text(self, text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """Chunk text into smaller pieces for embedding."""
        try:
            words = text.split()
            chunks = []
            
            for i in range(0, len(words), chunk_size - overlap):
                chunk = ' '.join(words[i:i + chunk_size])
                if chunk.strip():
                    chunks.append(chunk)
            
            return chunks
        except Exception as e:
            logger.error(f"Failed to chunk text: {e}")
            return [text]
    
    def create_document_chunks(self, document: VectorDocument, chunk_size: int = 512) -> List[VectorDocument]:
        """Create chunks from a document."""
        try:
            chunks = self.chunk_text(document.content, chunk_size)
            chunk_documents = []
            
            for i, chunk in enumerate(chunks):
                chunk_doc = VectorDocument(
                    document_id=f"{document.document_id}_chunk_{i}",
                    content=chunk,
                    title=document.title,
                    source=document.source,
                    document_type=document.document_type,
                    authors=document.authors,
                    publication_date=document.publication_date,
                    url=document.url,
                    chunk_index=i
                )
                chunk_documents.append(chunk_doc)
            
            return chunk_documents
        except Exception as e:
            logger.error(f"Failed to create document chunks: {e}")
            return [document]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        try:
            if not self.model:
                if not self.load_model():
                    return 0
            
            if hasattr(self.model, 'encode'):
                # SentenceTransformers model
                test_embedding = self.model.encode("test")
                return len(test_embedding)
            else:
                # Hugging Face transformers model
                test_embedding = self.generate_embedding("test")
                return len(test_embedding)
        except Exception as e:
            logger.error(f"Failed to get embedding dimension: {e}")
            return 0
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        try:
            # Convert to numpy arrays
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)
            
            # Compute cosine similarity
            dot_product = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            logger.error(f"Failed to compute similarity: {e}")
            return 0.0
    
    def find_most_similar(self, query_embedding: List[float], 
                         document_embeddings: List[List[float]], 
                         top_k: int = 10) -> List[Dict[str, Any]]:
        """Find most similar documents to a query embedding."""
        try:
            similarities = []
            
            for i, doc_embedding in enumerate(document_embeddings):
                similarity = self.compute_similarity(query_embedding, doc_embedding)
                similarities.append({
                    "index": i,
                    "similarity": similarity
                })
            
            # Sort by similarity and return top_k
            similarities.sort(key=lambda x: x["similarity"], reverse=True)
            return similarities[:top_k]
        except Exception as e:
            logger.error(f"Failed to find most similar documents: {e}")
            return []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        try:
            info = {
                "model_name": self.model_name,
                "model_type": "SentenceTransformer" if hasattr(self.model, 'encode') else "HuggingFace",
                "device": self.device,
                "embedding_dimension": self.get_embedding_dimension()
            }
            
            if hasattr(self.model, 'max_seq_length'):
                info["max_sequence_length"] = self.model.max_seq_length
            
            return info
        except Exception as e:
            logger.error(f"Failed to get model info: {e}")
            return {"error": str(e)}
