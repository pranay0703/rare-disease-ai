"""Configuration settings for the Rare Disease AI system."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database Configuration
    neo4j_uri: str = Field(default="bolt://localhost:7687", env="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", env="NEO4J_USER")
    neo4j_password: str = Field(default="password", env="NEO4J_PASSWORD")
    
    postgres_host: str = Field(default="localhost", env="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, env="POSTGRES_PORT")
    postgres_db: str = Field(default="rare_disease_ai", env="POSTGRES_DB")
    postgres_user: str = Field(default="postgres", env="POSTGRES_USER")
    postgres_password: str = Field(default="password", env="POSTGRES_PASSWORD")
    
    # Vector Database Configuration
    pinecone_api_key: Optional[str] = Field(default=None, env="PINECONE_API_KEY")
    pinecone_environment: Optional[str] = Field(default=None, env="PINECONE_ENVIRONMENT")
    pinecone_index_name: str = Field(default="rare-disease-embeddings", env="PINECONE_INDEX_NAME")
    
    weaviate_url: str = Field(default="http://localhost:8080", env="WEAVIATE_URL")
    weaviate_api_key: Optional[str] = Field(default=None, env="WEAVIATE_API_KEY")
    
    # Hugging Face Configuration
    huggingface_api_token: Optional[str] = Field(default=None, env="HUGGINGFACE_API_TOKEN")
    huggingface_model_name: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct", 
        env="HUGGINGFACE_MODEL_NAME"
    )
    
    # Data Paths
    mimic_data_path: str = Field(default="./data/raw/mimic-iv", env="MIMIC_DATA_PATH")
    hpo_data_path: str = Field(default="./data/external/hpo", env="HPO_DATA_PATH")
    ordo_data_path: str = Field(default="./data/external/ordo", env="ORDO_DATA_PATH")
    
    # Application Configuration
    debug: bool = Field(default=True, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    max_retrieval_results: int = Field(default=10, env="MAX_RETRIEVAL_RESULTS")
    confidence_threshold: float = Field(default=0.7, env="CONFIDENCE_THRESHOLD")
    
    # Model Configuration
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    max_context_length: int = 4096
    temperature: float = 0.1
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
