import subprocess
import time
import os
import sys

def run_services():
    print("="*60)
    print("🚀 LAUNCHING LAB 2 CONSOLIDATED DEPLOYMENTS")
    print("   (Includes ANN, CNN-Fruits, LSTM, RNN, CNN-Pneumonia)")
    print("="*60)
    
    # Define paths relative to this script
    # script location: .../kharraz_venv/LAB 2/runlab2.py
    LAB2_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Start FastAPI (Port 8020)
    print("\n[1/3] Starting FastAPI on Port 8020...")
    fastapi_cwd = os.path.join(LAB2_DIR, "fastapi")
    fastapi_cmd = [sys.executable, "-m", "uvicorn", "main:app", "--reload", "--port", "8020"]
    
    try:
        p_fastapi = subprocess.Popen(fastapi_cmd, cwd=fastapi_cwd, shell=True)
        print("✅ FastAPI started on http://localhost:8020")
    except Exception as e:
        print(f"❌ FastAPI failed to start: {e}")

    # 2. Start Django (Port 8021)
    print("\n[2/3] Starting Django on Port 8021...")
    django_cwd = os.path.join(LAB2_DIR, "django")
    django_cmd = [sys.executable, "manage.py", "runserver", "8021"]
    
    try:
        p_django = subprocess.Popen(django_cmd, cwd=django_cwd, shell=True)
        print("✅ Django started on http://localhost:8021")
    except Exception as e:
        print(f"❌ Django failed to start: {e}")

    # 3. Start Streamlit (Default Port 8501)
    print("\n[3/3] Starting Streamlit on Port 8501...")
    streamlit_path = os.path.join(LAB2_DIR, "streamlit", "main.py")
    streamlit_cmd = [sys.executable, "-m", "streamlit", "run", streamlit_path]
    
    try:
        p_streamlit = subprocess.Popen(streamlit_cmd, cwd=LAB2_DIR, shell=True)
        print("✅ Streamlit started on http://localhost:8501")
    except Exception as e:
        print(f"❌ Streamlit failed to start: {e}")

    print("\n" + "="*60)
    print("✨ ALL SERVICES RUNNING")
    print("="*60)
    print("📱 Streamlit UI : http://localhost:8501")
    print("⚡ FastAPI Docs : http://localhost:8020/docs")
    print("🌐 Django API   : http://localhost:8021/api/")
    print("="*60)
    print("Press Ctrl+C to stop all services...")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping all services...")
        p_fastapi.terminate()
        p_django.terminate()
        p_streamlit.terminate()
        print("Services stopped.")

if __name__ == "__main__":
    run_services()
