"""
Test script for all Lab 1 and Lab 2 deployments
"""
import os
import sys
import subprocess
import time

def test_streamlit_import():
    """Test if streamlit can import without errors"""
    try:
        import streamlit
        print("✅ Streamlit import successful")
        return True
    except Exception as e:
        print(f"❌ Streamlit import failed: {e}")
        return False

def test_fastapi_import():
    """Test if fastapi can import without errors"""
    try:
        import fastapi
        print("✅ FastAPI import successful")
        return True
    except Exception as e:
        print(f"❌ FastAPI import failed: {e}")
        return False

def test_django_import():
    """Test if django can import without errors"""
    try:
        import django
        print("✅ Django import successful")
        return True
    except Exception as e:
        print(f"❌ Django import failed: {e}")
        return False

def test_tensorflow_import():
    """Test if tensorflow can import without errors"""
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} import successful")
        return True
    except Exception as e:
        print(f"❌ TensorFlow import failed: {e}")
        return False

def check_file_exists(filepath):
    """Check if a file exists"""
    if os.path.exists(filepath):
        print(f"✅ Found: {filepath}")
        return True
    else:
        print(f"❌ Missing: {filepath}")
        return False

def main():
    print("="*60)
    print("TESTING DEEP LEARNING LABS SETUP")
    print("="*60)
    
    # Test imports
    print("\n📦 Testing Package Imports:")
    test_tensorflow_import()
    test_streamlit_import()
    test_fastapi_import()
    test_django_import()
    
    # Check LAB 1 structure
    print("\n📁 Checking LAB 1 Structure:")
    base = r"c:\Users\ProBook\Desktop\Lab_DL\kharraz_venv\LAB 1"
    
    check_file_exists(os.path.join(base, "README.md"))
    check_file_exists(os.path.join(base, "scripts", "train_ann.py"))
    check_file_exists(os.path.join(base, "scripts", "train_cnn.py"))
    check_file_exists(os.path.join(base, "scripts", "train_lstm.py"))
    check_file_exists(os.path.join(base, "scripts", "train_rnn.py"))
    check_file_exists(os.path.join(base, "deploy", "streamlit", "app.py"))
    check_file_exists(os.path.join(base, "deploy", "fastapi", "main.py"))
    check_file_exists(os.path.join(base, "deploy", "django", "manage.py"))
    
    # Check LAB 2 structure
    print("\n📁 Checking LAB 2 Structure:")
    base2 = r"c:\Users\ProBook\Desktop\Lab_DL\kharraz_venv\LAB 2"
    
    check_file_exists(os.path.join(base2, "README.md"))
    check_file_exists(os.path.join(base2, "streamlit", "main.py"))
    check_file_exists(os.path.join(base2, "fastapi", "main.py"))
    check_file_exists(os.path.join(base2, "django", "manage.py"))
    
    # Check if models exist
    print("\n🤖 Checking Trained Models:")
    models_dir = os.path.join(base, "models")
    check_file_exists(os.path.join(models_dir, "ann_model.keras"))
    check_file_exists(os.path.join(models_dir, "cnn_model.keras"))
    check_file_exists(os.path.join(models_dir, "lstm_model.keras"))
    check_file_exists(os.path.join(models_dir, "rnn_model.keras"))
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
