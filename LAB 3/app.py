import streamlit as st
import requests
import json

# Configuration
API_URL = "http://localhost:3000/chat"
PAGE_TITLE = "🎓 EMSI Chatbot Assistant"
PAGE_ICON = "🤖"

st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")

# Custom CSS for EMSI branding
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stChatMessage {
        border-radius: 15px;
        padding: 10px;
    }
    .stSidebar {
        background-color: #ffffff;
        border-right: 1px solid #e0e0e0;
    }
    h1 {
        color: #004d40;
    }
    </style>
""", unsafe_allow_html=True)

st.title(f"{PAGE_ICON} {PAGE_TITLE}")
st.markdown("Welcome to the **École Marocaine des Sciences de l'Ingénieur** intelligent assistant. Ask me anything about programs, admissions, or student life!")

# Sidebar Parameters
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Logo_EMSI.png/280px-Logo_EMSI.png", width=150)
    st.header("⚙️ Configuration")
    
    temperature = st.slider("Temperature (Creativity)", 0.0, 1.0, 0.3, 0.1)
    top_p = st.slider("Top-P (Nucleus)", 0.0, 1.0, 0.85, 0.05)
    top_k = st.slider("Top-K (Sampling)", 1, 100, 40, 5)
    
    st.markdown("---")
    st.markdown("### 📚 Status")
    try:
        health = requests.get("http://localhost:3000/health", timeout=2)
        if health.status_code == 200:
            st.success("Backend Online")
        else:
            st.error("Backend Error")
    except:
        st.error("Backend Offline")
        st.info("Run `uvicorn src.api:app --reload` to start the backend.")

# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bonjour! Je suis l'assistant EMSI. Comment puis-je vous aider aujourd'hui ?"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Posez votre question ici..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            payload = {
                "query": prompt,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k
            }
            
            with st.spinner("Thinking..."):
                response = requests.post(API_URL, json=payload)
                
            if response.status_code == 200:
                data = response.json()
                full_response = data["response"]
                message_placeholder.markdown(full_response)
            else:
                message_placeholder.error(f"Error: {response.status_code} - {response.text}")
                
        except Exception as e:
            message_placeholder.error(f"Connection Error: {e}")
            
        st.session_state.messages.append({"role": "assistant", "content": full_response})
