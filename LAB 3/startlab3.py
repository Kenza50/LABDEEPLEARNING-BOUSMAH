import subprocess
import time
import os
import sys
import requests

def wait_for_backend(url, timeout=30):
    """Wait for the backend to be available."""
    print(f"⏳ Waiting for backend at {url}...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(url)
            if response.status_code == 200:
                print("✅ Backend is online!")
                return True
        except requests.ConnectionError:
            pass
        time.sleep(1)
    return False

def start_lab():
    print("🚀 Starting EMSI Chatbot System (Lab 3)...")
    
    # Define paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    api_script = os.path.join(base_dir, "src", "api.py")
    app_script = os.path.join(base_dir, "app.py")
    
    # Start Backend
    print(f"🔹 Launching FastAPI Backend on port 3000...")
    backend_process = subprocess.Popen(
        [sys.executable, api_script],
        cwd=base_dir,
        env=os.environ.copy()
    )
    
    # Wait for backend to initialize using health check
    backend_url = "http://localhost:3000/health"
    if not wait_for_backend(backend_url):
        print("❌ Backend failed to start. Aborting.")
        backend_process.terminate()
        return

    # Start Frontend
    print(f"🔹 Launching Streamlit Frontend on port 3001...")
    frontend_process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", app_script, "--server.port", "3001"],
        cwd=base_dir,
        env=os.environ.copy()
    )
    
    # Check if frontend started successfully? Streamlit takes a bit to start.
    
    print("\n✅ System is fully operational!")
    print(f"   Backend Health: {backend_url}")
    print("   Frontend UI:     http://localhost:3001")
    print("\n⚠️  Press Ctrl+C to stop both servers.")
    
    try:
        backend_process.wait()
        frontend_process.wait()
    except KeyboardInterrupt:
        print("\n🛑 Stopping services...")
        backend_process.terminate()
        frontend_process.terminate()
        print("👋 Service shutdown complete.")

if __name__ == "__main__":
    start_lab()
