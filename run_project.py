#!/usr/bin/env python3
"""
Portfolio Project Launcher
Easily launch any Streamlit project from the portfolio
"""

import sys
import os
import subprocess
import webbrowser
from pathlib import Path

# Project configurations
PROJECTS = {
    "customer-segmentation": {
        "name": "Customer Segmentation Analysis",
        "description": "K-means clustering for customer behavior analysis",
        "port": 8501
    },
    "predictive-dashboard": {
        "name": "Predictive Analytics Dashboard", 
        "description": "Sales forecasting with machine learning",
        "port": 8502
    },
    "sentiment-analysis": {
        "name": "Sentiment Analysis Tool",
        "description": "NLP sentiment classification for social media",
        "port": 8503
    },
    "fraud-detection": {
        "name": "Fraud Detection System",
        "description": "ML system for transaction fraud detection",
        "port": 8504
    },
    "recommendation-engine": {
        "name": "E-commerce Recommendation Engine",
        "description": "Collaborative filtering for product recommendations",
        "port": 8505
    },
    "market-basket-analysis": {
        "name": "Market Basket Analysis",
        "description": "Association rule mining for purchase patterns",
        "port": 8506
    },
    "churn-prediction": {
        "name": "Customer Churn Prediction",
        "description": "ML model for customer churn prediction",
        "port": 8507
    }
}

def install_requirements(project_path):
    """Install requirements for a project"""
    requirements_file = project_path / "requirements.txt"
    if requirements_file.exists():
        print(f"Installing requirements for {project_path.name}...")
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ], check=True)
        print("✅ Requirements installed successfully!")
    else:
        print("⚠️ No requirements.txt found")

def run_streamlit_app(project_path, port):
    """Run a Streamlit app"""
    app_file = project_path / "app.py"
    if app_file.exists():
        print(f"🚀 Starting Streamlit app on port {port}...")
        print(f"📱 App will open at: http://localhost:{port}")
        
        # Start Streamlit with custom port
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", str(app_file),
            "--server.port", str(port),
            "--server.headless", "true"
        ])
        
        # Open browser after a short delay
        webbrowser.open(f"http://localhost:{port}")
        
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\n🛑 Stopping the application...")
            process.terminate()
    else:
        print("❌ app.py not found in project directory")

def list_projects():
    """List all available projects"""
    print("\n📂 Available Projects:")
    print("=" * 50)
    for key, project in PROJECTS.items():
        print(f"🔸 {key}")
        print(f"   📌 {project['name']}")
        print(f"   📄 {project['description']}")
        print(f"   🌐 Port: {project['port']}")
        print()

def main():
    """Main function"""
    print("🎯 Portfolio Project Launcher")
    print("=" * 40)
    
    if len(sys.argv) < 2:
        print("Usage: python run_project.py <project-name> [--install-only]")
        list_projects()
        return
    
    project_name = sys.argv[1]
    install_only = "--install-only" in sys.argv
    
    if project_name not in PROJECTS:
        print(f"❌ Project '{project_name}' not found!")
        list_projects()
        return
    
    project_info = PROJECTS[project_name]
    project_path = Path("projects") / project_name
    
    if not project_path.exists():
        print(f"❌ Project directory not found: {project_path}")
        return
    
    print(f"🎯 Selected: {project_info['name']}")
    print(f"📁 Directory: {project_path}")
    print()
    
    # Install requirements
    try:
        install_requirements(project_path)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return
    
    if install_only:
        print("✅ Requirements installation complete!")
        return
    
    # Change to project directory
    os.chdir(project_path)
    
    # Run the app
    try:
        run_streamlit_app(Path("."), project_info['port'])
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to start application: {e}")
    except FileNotFoundError:
        print("❌ Streamlit not found. Please install with: pip install streamlit")

if __name__ == "__main__":
    main()