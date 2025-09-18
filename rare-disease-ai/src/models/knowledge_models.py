"""Knowledge graph models for the Rare Disease AI system."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class OntologyTerm(BaseModel):
    """Base ontology term model."""
    term_id: str = Field(..., description="Unique ontology term identifier")
    name: str = Field(..., description="Human-readable term name")
    definition: Optional[str] = Field(None, description="Term definition")
    synonyms: List[str] = Field(default_factory=list, description="Alternative names")
    ontology: str = Field(..., description="Source ontology (HPO, ORDO, etc.)")
    
    # Ontology metadata
    is_obsolete: bool = Field(default=False, description="Whether term is obsolete")
    created_date: Optional[datetime] = Field(None, description="When term was created")
    last_modified: Optional[datetime] = Field(None, description="Last modification date")


class Phenotype(OntologyTerm):
    """Phenotype model extending OntologyTerm."""
    hpo_id: str = Field(..., description="HPO identifier")
    category: Optional[str] = Field(None, description="Phenotype category")
    frequency: Optional[str] = Field(None, description="Frequency of occurrence")
    
    # Phenotype-specific attributes
    severity: Optional[str] = Field(None, description="Typical severity level")
    age_of_onset: Optional[str] = Field(None, description="Typical age of onset")
    inheritance_pattern: Optional[str] = Field(None, description="Inheritance pattern")
    
    # Relationships
    parent_phenotypes: List[str] = Field(default_factory=list, description="Parent phenotype IDs")
    child_phenotypes: List[str] = Field(default_factory=list, description="Child phenotype IDs")
    associated_diseases: List[str] = Field(default_factory=list, description="Associated disease IDs")
    associated_genes: List[str] = Field(default_factory=list, description="Associated gene IDs")


class Disease(OntologyTerm):
    """Disease model extending OntologyTerm."""
    ordo_id: str = Field(..., description="ORDO identifier")
    mondo_id: Optional[str] = Field(None, description="MONDO identifier")
    icd10_code: Optional[str] = Field(None, description="ICD-10 code")
    icd9_code: Optional[str] = Field(None, description="ICD-9 code")
    
    # Disease classification
    category: Optional[str] = Field(None, description="Disease category")
    prevalence: Optional[str] = Field(None, description="Disease prevalence")
    inheritance: Optional[str] = Field(None, description="Inheritance pattern")
    age_of_onset: Optional[str] = Field(None, description="Typical age of onset")
    
    # Clinical information
    symptoms: List[str] = Field(default_factory=list, description="Associated symptom IDs")
    genes: List[str] = Field(default_factory=list, description="Associated gene IDs")
    treatments: List[str] = Field(default_factory=list, description="Available treatments")
    
    # Diagnostic criteria
    diagnostic_criteria: List[str] = Field(default_factory=list, description="Diagnostic criteria")
    differential_diagnoses: List[str] = Field(default_factory=list, description="Differential diagnosis IDs")
    
    # Rare disease specific
    is_rare: bool = Field(default=True, description="Whether this is a rare disease")
    orphanet_number: Optional[str] = Field(None, description="Orphanet number")


class Gene(OntologyTerm):
    """Gene model extending OntologyTerm."""
    gene_symbol: str = Field(..., description="Gene symbol")
    gene_id: str = Field(..., description="Gene identifier")
    chromosome: Optional[str] = Field(None, description="Chromosome location")
    genomic_coordinates: Optional[str] = Field(None, description="Genomic coordinates")
    
    # Gene information
    gene_type: Optional[str] = Field(None, description="Type of gene")
    function: Optional[str] = Field(None, description="Gene function")
    expression_pattern: Optional[str] = Field(None, description="Expression pattern")
    
    # Relationships
    associated_diseases: List[str] = Field(default_factory=list, description="Associated disease IDs")
    associated_phenotypes: List[str] = Field(default_factory=list, description="Associated phenotype IDs")
    protein_products: List[str] = Field(default_factory=list, description="Protein product IDs")


class KnowledgeGraphNode(BaseModel):
    """Knowledge graph node model."""
    node_id: str = Field(..., description="Unique node identifier")
    node_type: str = Field(..., description="Type of node (phenotype, disease, gene, etc.)")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Node properties")
    
    # Graph metadata
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    source: str = Field(..., description="Source of the node data")


class KnowledgeGraphEdge(BaseModel):
    """Knowledge graph edge model."""
    edge_id: str = Field(..., description="Unique edge identifier")
    source_node_id: str = Field(..., description="Source node ID")
    target_node_id: str = Field(..., description="Target node ID")
    relationship_type: str = Field(..., description="Type of relationship")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Edge properties")
    
    # Graph metadata
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    source: str = Field(..., description="Source of the edge data")
    confidence: Optional[float] = Field(None, description="Confidence in relationship")


class GraphQuery(BaseModel):
    """Graph query model."""
    query_id: str = Field(..., description="Unique query identifier")
    query_type: str = Field(..., description="Type of graph query")
    cypher_query: str = Field(..., description="Cypher query string")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Query parameters")
    
    # Query metadata
    created_at: datetime = Field(default_factory=datetime.now)
    execution_time: Optional[float] = Field(None, description="Query execution time")
    result_count: Optional[int] = Field(None, description="Number of results returned")


class GraphQueryResult(BaseModel):
    """Graph query result model."""
    result_id: str = Field(..., description="Unique result identifier")
    query_id: str = Field(..., description="Associated query ID")
    
    # Results
    nodes: List[KnowledgeGraphNode] = Field(default_factory=list, description="Retrieved nodes")
    edges: List[KnowledgeGraphEdge] = Field(default_factory=list, description="Retrieved edges")
    paths: List[List[str]] = Field(default_factory=list, description="Path results")
    
    # Metadata
    execution_time: float = Field(..., description="Query execution time")
    result_count: int = Field(..., description="Total number of results")
    created_at: datetime = Field(default_factory=datetime.now)


class VectorDocument(BaseModel):
    """Vector document model for semantic search."""
    document_id: str = Field(..., description="Unique document identifier")
    content: str = Field(..., description="Document content")
    title: Optional[str] = Field(None, description="Document title")
    source: str = Field(..., description="Document source")
    document_type: str = Field(..., description="Type of document")
    
    # Metadata
    authors: List[str] = Field(default_factory=list, description="Document authors")
    publication_date: Optional[datetime] = Field(None, description="Publication date")
    url: Optional[str] = Field(None, description="Document URL")
    
    # Vector information
    embedding: Optional[List[float]] = Field(None, description="Document embedding vector")
    chunk_index: Optional[int] = Field(None, description="Chunk index if document is chunked")
    
    # Search metadata
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class VectorSearchResult(BaseModel):
    """Vector search result model."""
    result_id: str = Field(..., description="Unique result identifier")
    document: VectorDocument = Field(..., description="Retrieved document")
    similarity_score: float = Field(..., description="Similarity score (0-1)")
    rank: int = Field(..., description="Result rank")
    
    # Search metadata
    query_text: str = Field(..., description="Original query text")
    search_time: float = Field(..., description="Search execution time")
    created_at: datetime = Field(default_factory=datetime.now)
