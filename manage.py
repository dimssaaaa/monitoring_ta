#!/usr/bin/env python3
"""
Utility script for GitHub Actions + DagsHub setup and management
Usage: python manage.py [command]
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


class ProjectManager:
    """Manage GitHub Actions and DagsHub setup"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.env_file = self.project_root / ".env"
        self.workflow_file = self.project_root / ".github/workflows/model-training.yml"
    
    def setup_local(self):
        """Setup local development environment"""
        print("=" * 60)
        print("Setting up local development environment...")
        print("=" * 60)
        
        # Install dependencies
        print("\n[1/3] Installing dependencies...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                          check=True, cwd=self.project_root)
            print("✓ Dependencies installed")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install dependencies: {e}")
            return False
        
        # Check .env
        print("\n[2/3] Checking .env file...")
        if self.env_file.exists():
            print("✓ .env file already exists")
        else:
            print("⚠ .env file not found. Run 'python manage.py create-env'")
        
        # Test imports
        print("\n[3/3] Testing imports...")
        try:
            import mlflow
            import sklearn
            import pandas
            import numpy
            print("✓ All imports successful")
        except ImportError as e:
            print(f"✗ Import failed: {e}")
            return False
        
        print("\n" + "=" * 60)
        print("✓ Local setup complete!")
        print("=" * 60)
        return True
    
    def create_env(self):
        """Create .env file interactively"""
        print("=" * 60)
        print("Creating .env file")
        print("=" * 60)
        
        if self.env_file.exists():
            response = input("\n.env file already exists. Overwrite? (y/n): ")
            if response.lower() != 'y':
                print("Cancelled.")
                return False
        
        username = input("\nEnter DagsHub username: ").strip()
        token = input("Enter DagsHub token: ").strip()
        
        if not username or not token:
            print("✗ Username and token are required")
            return False
        
        env_content = f"""# DagsHub Configuration
DAGSHUB_USERNAME={username}
DAGSHUB_TOKEN={token}

# MLflow Configuration
MLFLOW_TRACKING_URI=https://dagshub.com/{username}/monitoring_ta.mlflow
MLFLOW_TRACKING_USERNAME={username}
MLFLOW_TRACKING_PASSWORD={token}

# Local development
MLFLOW_BACKEND_STORE_URI=./mlruns
PYTHONPATH=.
"""
        
        self.env_file.write_text(env_content)
        print(f"\n✓ Created .env file")
        print(f"  Location: {self.env_file}")
        print("  ⚠ Make sure .env is in .gitignore!")
        return True
    
    def train(self):
        """Run model training locally"""
        print("=" * 60)
        print("Running model training...")
        print("=" * 60)
        
        # Load env
        if self.env_file.exists():
            from dotenv import load_dotenv
            load_dotenv(self.env_file)
        
        try:
            subprocess.run([sys.executable, "train_model.py"], 
                          check=True, cwd=self.project_root)
            print("\n✓ Training completed!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Training failed: {e}")
            return False
    
    def preprocess(self):
        """Run data preprocessing"""
        print("=" * 60)
        print("Running data preprocessing...")
        print("=" * 60)
        
        try:
            subprocess.run([sys.executable, "preprocessing/preprocess.py"], 
                          check=True, cwd=self.project_root)
            print("\n✓ Preprocessing completed!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Preprocessing failed: {e}")
            return False
    
    def test_mlflow(self):
        """Test MLflow connection"""
        print("=" * 60)
        print("Testing MLflow connection...")
        print("=" * 60)
        
        # Load env
        if self.env_file.exists():
            from dotenv import load_dotenv
            load_dotenv(self.env_file)
        
        try:
            import mlflow
            
            print("\nAttempting to connect to MLflow...")
            mlflow.set_experiment("test_connection")
            
            with mlflow.start_run():
                mlflow.log_param("test", "connection_test")
                mlflow.log_metric("status", 1)
                run_id = mlflow.active_run().info.run_id
            
            print(f"✓ MLflow connection successful!")
            print(f"  Test Run ID: {run_id}")
            return True
        except Exception as e:
            print(f"✗ MLflow connection failed: {e}")
            print(f"  Check your .env file and DagsHub credentials")
            return False
    
    def view_results(self):
        """Show latest results"""
        print("=" * 60)
        print("Latest Training Results")
        print("=" * 60)
        
        metrics_file = self.project_root / "model_metrics.csv"
        
        if metrics_file.exists():
            print("\nModel Metrics:")
            with open(metrics_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    print(f"  {line.strip()}")
        else:
            print("\n⚠ No metrics file found")
            print("  Run 'python manage.py train' first")
        
        outputs_dir = self.project_root / "Workflow-CI/outputs"
        if outputs_dir.exists():
            print("\nStored Artifacts:")
            for file in outputs_dir.glob("*"):
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"  - {file.name} ({size_mb:.2f} MB)")
        else:
            print("\n⚠ No artifacts directory found")
    
    def clean(self):
        """Clean up generated files"""
        print("=" * 60)
        print("Cleaning up...")
        print("=" * 60)
        
        # Remove MLflow runs
        mlruns = self.project_root / "mlruns"
        if mlruns.exists():
            import shutil
            shutil.rmtree(mlruns)
            print("✓ Removed mlruns/")
        
        # Remove model artifacts
        outputs = self.project_root / "Workflow-CI/outputs"
        if outputs.exists():
            import shutil
            shutil.rmtree(outputs)
            print("✓ Removed model artifacts")
        
        # Remove metrics
        metrics_file = self.project_root / "model_metrics.csv"
        if metrics_file.exists():
            metrics_file.unlink()
            print("✓ Removed model_metrics.csv")
        
        print("\n✓ Cleanup complete!")
    
    def status(self):
        """Show setup status"""
        print("=" * 60)
        print("Setup Status")
        print("=" * 60)
        
        checks = {
            ".env file": self.env_file.exists(),
            "Workflow file": self.workflow_file.exists(),
            "requirements.txt": (self.project_root / "requirements.txt").exists(),
            "train_model.py": (self.project_root / "train_model.py").exists(),
            "Model artifacts": (self.project_root / "Workflow-CI/outputs").exists(),
        }
        
        print()
        for check, status in checks.items():
            symbol = "✓" if status else "✗"
            print(f"{symbol} {check}")
        
        # Check dependencies
        print("\nDependencies:")
        deps = ["mlflow", "sklearn", "pandas", "numpy", "dagshub"]
        for dep in deps:
            try:
                __import__(dep if dep != "sklearn" else "sklearn")
                print(f"✓ {dep}")
            except ImportError:
                print(f"✗ {dep}")


def main():
    parser = argparse.ArgumentParser(
        description="GitHub Actions + DagsHub Project Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python manage.py setup        # Setup local environment
  python manage.py create-env   # Create .env file
  python manage.py train        # Run training
  python manage.py preprocess   # Run preprocessing
  python manage.py test-mlflow  # Test MLflow connection
  python manage.py results      # Show latest results
  python manage.py status       # Show setup status
  python manage.py clean        # Clean generated files
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    subparsers.add_parser('setup', help='Setup local environment')
    subparsers.add_parser('create-env', help='Create .env file')
    subparsers.add_parser('train', help='Run model training')
    subparsers.add_parser('preprocess', help='Run data preprocessing')
    subparsers.add_parser('test-mlflow', help='Test MLflow connection')
    subparsers.add_parser('results', help='Show latest results')
    subparsers.add_parser('status', help='Show setup status')
    subparsers.add_parser('clean', help='Clean generated files')
    
    args = parser.parse_args()
    
    manager = ProjectManager()
    
    if not args.command:
        parser.print_help()
        return 0
    
    # Map commands to methods
    commands = {
        'setup': manager.setup_local,
        'create-env': manager.create_env,
        'train': manager.train,
        'preprocess': manager.preprocess,
        'test-mlflow': manager.test_mlflow,
        'results': manager.view_results,
        'status': manager.status,
        'clean': manager.clean,
    }
    
    if args.command in commands:
        success = commands[args.command]()
        return 0 if success else 1
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
