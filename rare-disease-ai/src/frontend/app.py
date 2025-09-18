"""
Streamlit frontend for the Rare Disease AI system.
"""

import streamlit as st
import logging
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.graph_construction import GraphQueries
from src.vector_db import VectorQueries
from src.database import postgres_client
from src.config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Rare Disease AI",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .result-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

def initialize_connections():
    """Initialize database connections."""
    if 'graph_queries' not in st.session_state:
        st.session_state.graph_queries = GraphQueries()
        st.session_state.graph_queries.connect()
    
    if 'vector_queries' not in st.session_state:
        st.session_state.vector_queries = VectorQueries()
        st.session_state.vector_queries.connect()
    
    if 'postgres_connected' not in st.session_state:
        st.session_state.postgres_connected = postgres_client.connect()

def display_header():
    """Display the main header."""
    st.markdown('<h1 class="main-header">🧬 Rare Disease AI Diagnostic System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p style="font-size: 1.2rem; color: #666;">
            A hybrid Graph-RAG system integrating Knowledge Graphs, Vector Search, and SQL for rare disease diagnostics
        </p>
    </div>
    """, unsafe_allow_html=True)

def display_sidebar():
    """Display the sidebar with navigation."""
    st.sidebar.title("Navigation")
    
    page = st.sidebar.selectbox(
        "Choose a page",
        ["🏠 Home", "🔍 Symptom Analysis", "📚 Literature Search", "📊 Database Statistics", "⚙️ Settings"]
    )
    
    st.sidebar.markdown("---")
    
    # System status
    st.sidebar.markdown("### System Status")
    
    # Check connections
    graph_status = "🟢 Connected" if st.session_state.get('graph_queries') else "🔴 Disconnected"
    vector_status = "🟢 Connected" if st.session_state.get('vector_queries') else "🔴 Disconnected"
    sql_status = "🟢 Connected" if st.session_state.get('postgres_connected') else "🔴 Disconnected"
    
    st.sidebar.markdown(f"**Knowledge Graph:** {graph_status}")
    st.sidebar.markdown(f"**Vector Database:** {vector_status}")
    st.sidebar.markdown(f"**SQL Database:** {sql_status}")
    
    return page

def display_home_page():
    """Display the home page."""
    st.markdown('<h2 class="section-header">Welcome to Rare Disease AI</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🔍 Symptom Analysis</h3>
            <p>Enter patient symptoms to get AI-powered diagnostic suggestions based on our knowledge graph and medical literature.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📚 Literature Search</h3>
            <p>Search through biomedical literature and case studies to find relevant information for rare disease research.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Database Statistics</h3>
            <p>View statistics about our knowledge graph, vector database, and structured EHR data.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<h3 class="section-header">System Architecture</h3>', unsafe_allow_html=True)
    
    # Create a simple architecture diagram
    fig = go.Figure()
    
    # Add nodes
    fig.add_trace(go.Scatter(
        x=[1, 2, 3, 4, 5],
        y=[1, 1, 1, 1, 1],
        mode='markers+text',
        marker=dict(size=50, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']),
        text=['Neo4j<br>Knowledge Graph', 'Vector DB<br>Literature', 'PostgreSQL<br>EHR Data', 'Hugging Face<br>LLM', 'Streamlit<br>Frontend'],
        textposition="middle center",
        textfont=dict(size=10),
        name="Components"
    ))
    
    # Add connections
    for i in range(4):
        fig.add_trace(go.Scatter(
            x=[i+1, i+2],
            y=[1, 1],
            mode='lines',
            line=dict(color='gray', width=2),
            showlegend=False
        ))
    
    fig.update_layout(
        title="Hybrid Graph-RAG Architecture",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=300,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

def display_symptom_analysis():
    """Display the symptom analysis page."""
    st.markdown('<h2 class="section-header">🔍 Symptom Analysis</h2>', unsafe_allow_html=True)
    
    # Input form
    with st.form("symptom_analysis_form"):
        st.markdown("### Enter Patient Symptoms")
        
        col1, col2 = st.columns(2)
        
        with col1:
            symptoms_input = st.text_area(
                "Symptoms (one per line or comma-separated)",
                placeholder="ataxia\nnystagmus\nhearing loss",
                height=100
            )
            
            age = st.number_input("Patient Age", min_value=0, max_value=120, value=25)
            gender = st.selectbox("Gender", ["Male", "Female", "Other", "Unknown"])
        
        with col2:
            additional_info = st.text_area(
                "Additional Clinical Information",
                placeholder="Family history, previous diagnoses, medications, etc.",
                height=100
            )
            
            max_results = st.slider("Maximum Results", 1, 20, 10)
        
        submitted = st.form_submit_button("Analyze Symptoms", type="primary")
    
    if submitted and symptoms_input:
        # Process symptoms
        symptoms = [s.strip() for s in symptoms_input.replace('\n', ',').split(',') if s.strip()]
        
        if symptoms:
            with st.spinner("Analyzing symptoms..."):
                # Search knowledge graph
                diseases = st.session_state.graph_queries.find_diseases_by_symptoms(symptoms, max_results)
                
                # Search literature
                literature_results = st.session_state.vector_queries.search_by_symptoms(symptoms, max_results)
                
                # Display results
                if diseases:
                    st.markdown('<h3 class="section-header">🎯 Potential Diagnoses</h3>', unsafe_allow_html=True)
                    
                    for i, disease in enumerate(diseases, 1):
                        with st.expander(f"{i}. {disease['disease_name']} (Score: {disease['symptom_count']})"):
                            st.write(f"**Definition:** {disease.get('disease_definition', 'N/A')}")
                            st.write(f"**Category:** {disease.get('disease_category', 'N/A')}")
                            st.write(f"**Prevalence:** {disease.get('prevalence', 'N/A')}")
                            st.write(f"**Is Rare Disease:** {'Yes' if disease.get('is_rare') else 'No'}")
                            
                            if disease.get('matched_symptoms'):
                                st.write("**Matched Symptoms:**")
                                for symptom in disease['matched_symptoms']:
                                    st.write(f"- {symptom}")
                
                if literature_results:
                    st.markdown('<h3 class="section-header">📚 Relevant Literature</h3>', unsafe_allow_html=True)
                    
                    for i, result in enumerate(literature_results, 1):
                        with st.expander(f"{i}. {result['title']} (Similarity: {result['similarity_score']:.3f})"):
                            st.write(f"**Source:** {result['source']}")
                            st.write(f"**Type:** {result['document_type']}")
                            st.write(f"**Content:** {result['content'][:500]}...")
                            
                            if result.get('authors'):
                                st.write(f"**Authors:** {', '.join(result['authors'])}")
                            
                            if result.get('url'):
                                st.write(f"**URL:** {result['url']}")
                
                # Display summary
                st.markdown('<h3 class="section-header">📊 Analysis Summary</h3>', unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Symptoms Analyzed", len(symptoms))
                
                with col2:
                    st.metric("Potential Diagnoses", len(diseases))
                
                with col3:
                    st.metric("Literature Sources", len(literature_results))

def display_literature_search():
    """Display the literature search page."""
    st.markdown('<h2 class="section-header">📚 Literature Search</h2>', unsafe_allow_html=True)
    
    # Search form
    with st.form("literature_search_form"):
        col1, col2 = st.columns([3, 1])
        
        with col1:
            search_query = st.text_input(
                "Search Query",
                placeholder="Enter your search terms (e.g., 'ataxia-telangiectasia treatment')"
            )
        
        with col2:
            search_type = st.selectbox(
                "Search Type",
                ["General", "Disease-Specific", "Treatment", "Case Studies", "Genetics"]
            )
        
        max_results = st.slider("Maximum Results", 1, 50, 20)
        
        submitted = st.form_submit_button("Search Literature", type="primary")
    
    if submitted and search_query:
        with st.spinner("Searching literature..."):
            # Perform search based on type
            if search_type == "General":
                results = st.session_state.vector_queries.search_similar_documents(search_query, max_results)
            elif search_type == "Disease-Specific":
                results = st.session_state.vector_queries.search_by_disease(search_query, max_results)
            elif search_type == "Treatment":
                results = st.session_state.vector_queries.search_treatment_options(search_query, max_results)
            elif search_type == "Case Studies":
                results = st.session_state.vector_queries.search_case_studies(search_query, max_results)
            elif search_type == "Genetics":
                results = st.session_state.vector_queries.search_genetic_causes(search_query, max_results)
            else:
                results = []
            
            # Display results
            if results:
                st.markdown(f'<h3 class="section-header">Found {len(results)} Results</h3>', unsafe_allow_html=True)
                
                for i, result in enumerate(results, 1):
                    with st.expander(f"{i}. {result['title']} (Similarity: {result['similarity_score']:.3f})"):
                        st.write(f"**Source:** {result['source']}")
                        st.write(f"**Type:** {result['document_type']}")
                        st.write(f"**Content:** {result['content']}")
                        
                        if result.get('authors'):
                            st.write(f"**Authors:** {', '.join(result['authors'])}")
                        
                        if result.get('publication_date'):
                            st.write(f"**Publication Date:** {result['publication_date']}")
                        
                        if result.get('url'):
                            st.write(f"**URL:** {result['url']}")
            else:
                st.warning("No results found for your search query.")

def display_database_statistics():
    """Display database statistics."""
    st.markdown('<h2 class="section-header">📊 Database Statistics</h2>', unsafe_allow_html=True)
    
    # Get statistics
    with st.spinner("Loading statistics..."):
        # Graph statistics
        graph_stats = st.session_state.graph_queries.get_graph_statistics()
        
        # Vector database statistics
        vector_stats = st.session_state.vector_queries.get_search_statistics()
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Knowledge Graph Nodes", graph_stats.get('total_nodes', 0))
        
        with col2:
            st.metric("Knowledge Graph Edges", graph_stats.get('total_edges', 0))
        
        with col3:
            st.metric("Node Types", graph_stats.get('node_type_count', 0))
        
        with col4:
            st.metric("Edge Types", graph_stats.get('edge_type_count', 0))
        
        # Node type distribution
        if graph_stats.get('node_type_distribution'):
            st.markdown('<h3 class="section-header">Node Type Distribution</h3>', unsafe_allow_html=True)
            
            node_data = []
            for item in graph_stats['node_type_distribution']:
                node_data.append({
                    'Node Type': ', '.join(item.get('node_type', [])),
                    'Count': item.get('count', 0)
                })
            
            if node_data:
                df = pd.DataFrame(node_data)
                fig = px.bar(df, x='Node Type', y='Count', title="Knowledge Graph Node Distribution")
                st.plotly_chart(fig, use_container_width=True)
        
        # Edge type distribution
        if graph_stats.get('edge_type_distribution'):
            st.markdown('<h3 class="section-header">Edge Type Distribution</h3>', unsafe_allow_html=True)
            
            edge_data = []
            for item in graph_stats['edge_type_distribution']:
                edge_data.append({
                    'Edge Type': item.get('edge_type', 'Unknown'),
                    'Count': item.get('count', 0)
                })
            
            if edge_data:
                df = pd.DataFrame(edge_data)
                fig = px.bar(df, x='Edge Type', y='Count', title="Knowledge Graph Edge Distribution")
                st.plotly_chart(fig, use_container_width=True)
        
        # Vector database info
        if vector_stats.get('model_info'):
            st.markdown('<h3 class="section-header">Vector Database Information</h3>', unsafe_allow_html=True)
            
            model_info = vector_stats['model_info']
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Model:** {model_info.get('model_name', 'Unknown')}")
                st.write(f"**Type:** {model_info.get('model_type', 'Unknown')}")
            
            with col2:
                st.write(f"**Device:** {model_info.get('device', 'Unknown')}")
                st.write(f"**Dimension:** {model_info.get('embedding_dimension', 'Unknown')}")

def display_settings():
    """Display settings page."""
    st.markdown('<h2 class="section-header">⚙️ Settings</h2>', unsafe_allow_html=True)
    
    st.markdown("### System Configuration")
    
    # Display current settings
    st.write(f"**Debug Mode:** {settings.debug}")
    st.write(f"**Log Level:** {settings.log_level}")
    st.write(f"**Max Retrieval Results:** {settings.max_retrieval_results}")
    st.write(f"**Confidence Threshold:** {settings.confidence_threshold}")
    
    st.markdown("### Database Connections")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Neo4j:**")
        st.write(f"- URI: {settings.neo4j_uri}")
        st.write(f"- User: {settings.neo4j_user}")
        
        st.write("**PostgreSQL:**")
        st.write(f"- Host: {settings.postgres_host}")
        st.write(f"- Database: {settings.postgres_db}")
    
    with col2:
        st.write("**Vector Database:**")
        if settings.pinecone_api_key:
            st.write("- Type: Pinecone")
            st.write(f"- Index: {settings.pinecone_index_name}")
        else:
            st.write("- Type: Weaviate")
            st.write(f"- URL: {settings.weaviate_url}")
        
        st.write("**Hugging Face:**")
        st.write(f"- Model: {settings.huggingface_model_name}")

def main():
    """Main function."""
    # Initialize connections
    initialize_connections()
    
    # Display header
    display_header()
    
    # Display sidebar and get page
    page = display_sidebar()
    
    # Display appropriate page
    if page == "🏠 Home":
        display_home_page()
    elif page == "🔍 Symptom Analysis":
        display_symptom_analysis()
    elif page == "📚 Literature Search":
        display_literature_search()
    elif page == "📊 Database Statistics":
        display_database_statistics()
    elif page == "⚙️ Settings":
        display_settings()

if __name__ == "__main__":
    main()
