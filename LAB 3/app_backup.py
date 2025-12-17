import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# --- Configuration de la page Streamlit ---
st.set_page_config(page_title="🤖 Chatbot Llama 3 (Ollama + Streamlit)", layout="wide")
st.title("💬 Chatbot Llama 3 (Ollama)")

# Définition du modèle à utiliser
MODEL_NAME = "llama3" # Assurez-vous d'avoir pull llama3 via Ollama

# --- Paramètres de Génération dans la Barre Latérale ---
st.sidebar.header("Paramètres LLM")
temperature = st.sidebar.slider(
    'Temperature (Diversité)', 0.0, 1.0, 0.7, 0.01
)
max_tokens = st.sidebar.slider(
    'Max Tokens (Longueur réponse)', 10, 4096, 512, 10
)
top_p = st.sidebar.slider(
    'Top P (Échantillonnage de noyau)', 0.0, 1.0, 0.9, 0.01
)
top_k = st.sidebar.slider(
    'Top K (Échantillonnage des meilleurs k)', 1, 100, 40, 1
)

# Fonction pour créer et mettre à jour l'instance du modèle
@st.cache_resource
def get_ollama_llm(model_name, temperature, max_tokens, top_p, top_k):
    """Initialise et retourne l'instance ChatOllama avec les paramètres."""
    # Les paramètres sont passés à 'model_kwargs' pour être utilisés par l'API Ollama
    return ChatOllama(
        model=model_name,
        temperature=temperature,
        # max_tokens n'est pas toujours supporté directement par ChatOllama via LangChain
        # mais la plupart des modèles le gèrent via le backend Ollama.
        # Nous pouvons l'inclure dans model_kwargs.
        model_kwargs={
            "temperature": temperature,
            "num_predict": max_tokens, # Équivalent de max_tokens dans Ollama
            "top_p": top_p,
            "top_k": top_k,
        },
    )

# Récupérer l'instance du LLM avec les paramètres actuels
llm = get_ollama_llm(MODEL_NAME, temperature, max_tokens, top_p, top_k)

# --- Gestion de l'Historique de Chat ---
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        AIMessage(content=f"Bonjour ! Je suis un assistant utilisant {MODEL_NAME} via Ollama. Comment puis-je vous aider ?")
    ]

# Affichage des messages précédents
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# --- Fonction de Réponse du Chatbot ---
def generate_response():
    # Préparer le contexte de la conversation pour le LLM
    # LangChain utilise le format 'Messages' pour l'historique de chat
    messages_history = st.session_state.messages

    # Ajouter une instruction système pour définir le comportement du chatbot
    system_prompt = SystemMessage(
        content="Vous êtes un assistant IA amical et utile basé sur Llama 3. Répondez de manière concise."
    )
    
    # Construire la liste complète des messages pour l'invocation du modèle
    full_messages = [system_prompt] + messages_history

    try:
        # Appeler le modèle
        with st.spinner("Llama 3 réfléchit..."):
            response = llm.invoke(full_messages)
            
        # Afficher et sauvegarder la réponse
        st.session_state.messages.append(AIMessage(content=response.content))
        with st.chat_message("assistant"):
            st.markdown(response.content)

    except Exception as e:
        st.error(f"Erreur lors de l'appel à Ollama : {e}")
        st.info("Vérifiez qu'Ollama est en cours d'exécution (`ollama serve`) et que le modèle `llama3` est téléchargé.")

# --- Champ de Saisie Utilisateur ---
if prompt := st.chat_input("Votre message"):
    # 1. Afficher le message de l'utilisateur
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Générer la réponse de l'assistant
    generate_response()

# Option pour effacer l'historique
if st.sidebar.button("Effacer l'historique"):
    st.session_state["messages"] = [
        AIMessage(content=f"Bonjour ! Je suis un assistant utilisant {MODEL_NAME} via Ollama. Comment puis-je vous aider ?")
    ]
    st.experimental_rerun()