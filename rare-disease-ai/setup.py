#!/usr/bin/env python3
"""
Setup script for the Rare Disease AI system.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 9):
        print("❌ Python 3.9 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def install_dependencies():
    """Install Python dependencies."""
    return run_command("pip install -r requirements.txt", "Installing Python dependencies")

def download_spacy_models():
    """Download required spaCy models."""
    models = ["en_core_sci_sm", "en_core_web_sm"]
    for model in models:
        if not run_command(f"python -m spacy download {model}", f"Downloading spaCy model: {model}"):
            print(f"⚠️  Warning: Failed to download {model}. You may need to install it manually.")

def create_directories():
    """Create necessary directories."""
    directories = [
        "data/raw",
        "data/processed", 
        "data/external",
        "logs",
        "config"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def create_env_file():
    """Create .env file from template."""
    env_file = Path(".env")
    if not env_file.exists():
        env_template = Path("config.env.example")
        if env_template.exists():
            env_file.write_text(env_template.read_text())
            print("✅ Created .env file from template")
        else:
            print("⚠️  Warning: No .env template found")
    else:
        print("✅ .env file already exists")

def main():
    """Main setup function."""
    print("🧬 Setting up Rare Disease AI system...")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Download spaCy models
    download_spacy_models()
    
    # Create .env file
    create_env_file()
    
    print("=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Configure your database connections in .env file")
    print("2. Start Neo4j and PostgreSQL databases")
    print("3. Run: python main.py (for demo)")
    print("4. Run: streamlit run src/frontend/app.py (for web interface)")

if __name__ == "__main__":
    main()
