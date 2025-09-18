# Hybrid Graph-RAG System for Rare Disease Diagnostics

## Overview

This project presents a hybrid Graph-RAG (Retrieval-Augmented Generation) system designed to enhance rare disease diagnostics by integrating knowledge graphs with advanced language models. The system leverages open-source large language models (LLMs) from Hugging Face to provide accurate and context-aware diagnostic assistance.

## Features

- **Knowledge Graph Integration**: Utilizes Neo4j to construct and query a comprehensive knowledge graph of rare diseases, symptoms, and related medical information
- **Retrieval-Augmented Generation**: Employs LLMs to generate diagnostic insights by retrieving relevant information from the knowledge graph
- **Vector Database Support**: Implements a vector database to store and retrieve embeddings, facilitating efficient similarity searches
- **Multi-modal Data Integration**: Combines structured EHR data, unstructured clinical notes, and biomedical literature
- **Explainable AI**: Provides traceable evidence and confidence scoring for all recommendations
- **Clinical Decision Support**: Designed specifically for rare disease diagnostics with evidence-based reasoning

## Architecture

The system implements a hybrid architecture with three core components:

1. **Knowledge Graph (Neo4j)**: Structured medical knowledge from HPO and ORDO ontologies with clinical entity relationships
2. **Vector Database (Pinecone/Weaviate)**: Semantic search over biomedical literature and research papers
3. **SQL Database (PostgreSQL)**: Structured EHR data from MIMIC-IV with optimized clinical schemas
4. **Hugging Face LLMs**: Open-source language models for synthesis and response generation

## Project Structure

```
rare-disease-ai/
├── src/
│   ├── config/              # Configuration management
│   ├── models/              # Data models and schemas
│   ├── database/            # Database clients (Neo4j, PostgreSQL, Vector)
│   ├── data_processing/     # MIMIC-IV data processing and NLP
│   ├── graph_construction/  # Knowledge graph building
│   ├── vector_db/           # Vector database operations
│   ├── rag_system/          # Hybrid RAG implementation
│   ├── llm_integration/     # Hugging Face LLM integration
│   ├── frontend/            # Streamlit web interface
│   └── orchestration/       # LangChain workflow orchestration
├── data/
│   ├── raw/                 # Raw data files
│   ├── processed/           # Processed data files
│   └── external/            # External ontologies and datasets
├── config/                  # Configuration files
├── tests/                   # Unit and integration tests
├── docs/                    # Documentation
├── main.py                  # Main entry point
├── demo.py                  # Demonstration script
├── setup.py                 # Automated setup script
├── requirements.txt         # Python dependencies
└── README.md               # Project documentation
```

## Setup Instructions

### Prerequisites

- Python 3.9+
- Neo4j Database (local or cloud)
- PostgreSQL Database
- Pinecone Account (or Weaviate for local deployment)
- Hugging Face Account (for model access)

### Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/rare-disease-ai.git
   cd rare-disease-ai
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure the Application**:
   Update the `config.env.example` file with your database credentials and rename it to `.env`:
   ```bash
   cp config.env.example .env
   # Edit .env with your credentials
   ```

4. **Start Databases**:
   ```bash
   # Start Neo4j (if using local installation)
   neo4j start

   # Start PostgreSQL (if using local installation)
   sudo service postgresql start
   ```

## Usage

### Running the Application

1. **Demo Mode (with sample data)**:
   ```bash
   python demo.py
   ```

2. **Web Interface**:
   ```bash
   streamlit run src/frontend/app.py
   ```

3. **Main Application**:
   ```bash
   python main.py
   ```

### Data Processing Pipeline

1. **Process MIMIC-IV Data**:
   ```bash
   python src/data_processing/process_mimic.py
   ```

2. **Build Knowledge Graph**:
   ```bash
   python src/graph_construction/build_knowledge_graph.py
   ```

3. **Setup Vector Database**:
   ```bash
   python src/vector_db/setup_vector_database.py
   ```

## Data Sources

- **MIMIC-IV**: Electronic Health Records from Beth Israel Deaconess Medical Center
- **HPO**: Human Phenotype Ontology for standardized phenotype descriptions
- **ORDO**: Orphanet Rare Disease Ontology for disease classifications
- **PubMed**: Biomedical literature for evidence-based reasoning

## Key Capabilities

### Diagnostic Support
- **Symptom Analysis**: Input patient symptoms to generate ranked diagnostic hypotheses
- **Literature Search**: Find relevant research papers and case studies
- **Treatment Options**: Identify potential treatments and interventions
- **Genetic Analysis**: Explore genetic causes and inheritance patterns

### Technical Features
- **Hybrid Retrieval**: Combines graph-based reasoning with semantic search
- **Multi-modal Analysis**: Integrates structured and unstructured data
- **Explainable AI**: Provides traceable evidence for all recommendations
- **Performance Optimization**: Indexed databases and efficient querying

## API Usage

### Knowledge Graph Queries
```python
from src.graph_construction import GraphQueries

graph_queries = GraphQueries()
diseases = graph_queries.find_diseases_by_symptoms(["ataxia", "nystagmus"])
```

### Vector Search
```python
from src.vector_db import VectorQueries

vector_queries = VectorQueries()
results = vector_queries.search_similar_documents("rare disease diagnosis")
```

### SQL Database Operations
```python
from src.database import postgres_client

patient_data = postgres_client.get_patient_lab_results("patient_123")
```

## Contributing

We welcome contributions to enhance the system's capabilities. Please follow these steps:

1. Fork the repository
2. Create a new branch for your feature or bug fix
3. Commit your changes with descriptive messages
4. Push your branch and submit a pull request

## Testing

Run the test suite:
```bash
python -m pytest tests/
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- MIMIC-IV dataset creators
- HPO and ORDO ontology maintainers
- Hugging Face for open-source models
- The medical AI research community

## Citation

If you use this system in your research, please cite:

```bibtex
@misc{rare-disease-ai,
  title={Hybrid Graph-RAG System for Rare Disease Diagnostics},
  author={Your Name},
  year={2024},
  url={https://github.com/your-username/rare-disease-ai}
}
```
