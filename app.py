import streamlit as st
import os
import yaml
from yaml.loader import SafeLoader
import streamlit_authenticator as stauth
from ibm_watsonx_ai.foundation_models import ModelInference
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="IBM AI Career Agent", page_icon="🎓", layout="wide")

with open('credentials.yaml') as file:
    config = yaml.load(file, Loader=SafeLoader)

authenticator = stauth.Authenticate(
    config['credentials'],
    config['cookie']['name'],
    config['cookie']['key'],
    config['cookie']['expiry_days']
)

try:
    authenticator.login()
except Exception as e:
    st.error(e)

if st.session_state["authentication_status"]:
    authenticator.logout(location='sidebar')
    st.sidebar.write(f"Welcome, *{st.session_state['name']}*")

    st.title("🎓 AI Career Pathway Agent")
    st.markdown("Powered by IBM watsonx & Meta Llama 3")

    IBM_API_KEY = os.getenv("IBM_API_KEY")
    IBM_PROJECT_ID = os.getenv("IBM_PROJECT_ID")
    IBM_URL = "https://us-south.ml.cloud.ibm.com"

    @st.cache_resource
    def load_llm():
        return ModelInference(
            model_id="meta-llama/llama-3-3-70b-instruct",
            credentials={"url": IBM_URL, "apikey": IBM_API_KEY},
            project_id=IBM_PROJECT_ID,
            params={"max_new_tokens": 1000, "temperature": 0.2} 
        )

    @st.cache_resource
    def load_db():
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    llm = load_llm()
    db = load_db()

    if "messages" not in st.session_state:
        st.session_state.messages = []
        welcome_msg = "Hello! I'm your AI Career Agent. I'm here to help you navigate your professional journey, identify skill gaps, and suggest the right IBM courses. How can I help you today?"
        st.session_state.messages.append({"role": "assistant", "content": welcome_msg})
    
    if "dynamic_follow_ups" not in st.session_state:
        st.session_state.dynamic_follow_ups = []
        
    if "selected_button_query" not in st.session_state:
        st.session_state.selected_button_query = None

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if len(st.session_state.messages) == 1:
        st.markdown("#### 💡 Suggested Questions to Start")
        cols = st.columns(5)
        initial_suggestions = [
            "What skills do I need for a Cloud Engineer role?",
            "Suggest 3 IBM courses for a beginner.",
            "How do I bridge the gap in my resume?",
            "What is Artificial Intelligence?",
            "Can you explain the learning path for Data Science?"
        ]
        for i, col in enumerate(cols):
            if col.button(initial_suggestions[i], key=f"init_{i}"):
                st.session_state.selected_button_query = initial_suggestions[i]
                st.rerun()

    elif st.session_state.dynamic_follow_ups:
        st.markdown("#### ✨ Continue the conversation:")
        cols = st.columns(min(len(st.session_state.dynamic_follow_ups), 4))
        for i, col in enumerate(cols):
            if i < 4:
                if col.button(st.session_state.dynamic_follow_ups[i], key=f"followup_{i}"):
                    st.session_state.selected_button_query = st.session_state.dynamic_follow_ups[i]
                    st.session_state.dynamic_follow_ups = []
                    st.rerun()

    user_input = st.chat_input("Type your question here...")
    final_query = user_input or st.session_state.selected_button_query

    if final_query:
        st.session_state.selected_button_query = None 
        st.session_state.dynamic_follow_ups = []

        with st.chat_message("user"):
            st.markdown(final_query)
        st.session_state.messages.append({"role": "user", "content": final_query})

        results = db.similarity_search_with_score(final_query, k=3)
        relevant_docs = [doc.page_content for doc, score in results if score < 0.6]
        context = "\n".join(relevant_docs) if relevant_docs else "No specific relevant context found."

        prompt = f"""You are a polite, accurate, and professional AI Career Advisor.

INSTRUCTIONS:
1. GREETINGS: If the user query is a simple greeting (like 'hello', 'hi', 'hey'), respond warmly and ask how you can assist with their career goals. DO NOT attempt to answer using the Context.
2. CONTEXT USAGE: For all other questions, use the Context provided to answer. If the context does not contain the answer, politely state that you don't have that specific information.
3. TONE: Maintain a professional, encouraging, and highly accurate tone. Never hallucinate course names or job requirements.
4. FORMATTING: Never mention "based on the context" or "the provided documents".
5. FOLLOW-UPS: You MUST generate exactly 4 relevant follow-up questions the user could ask next based on your response. 
You MUST format the end of your response EXACTLY like this:
[Your detailed answer here]
FOLLOW_UPS:
1. [First follow-up question]
2. [Second follow-up question]
3. [Third follow-up question]
4. [Fourth follow-up question]

Context: 
{context}

User Query: {final_query}
Assistant:"""

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your pathway..."):
                try:
                    raw_response = llm.generate_text(prompt=prompt)
                    
                    if "FOLLOW_UPS:" in raw_response:
                        parts = raw_response.split("FOLLOW_UPS:", 1)
                        main_text = parts[0].strip()
                        follow_ups_text = parts[1].strip()
                        
                        raw_questions = follow_ups_text.split('\n')
                        questions = [q.lstrip('1234567890.-* ').strip() for q in raw_questions if q.strip()]
                        
                        st.session_state.dynamic_follow_ups = questions
                    else:
                        main_text = raw_response.strip()

                    st.markdown(main_text)
                    st.session_state.messages.append({"role": "assistant", "content": main_text})
                    
                    if st.session_state.dynamic_follow_ups:
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"I encountered an error. Please try again. Error: {e}")

elif st.session_state["authentication_status"] is False:
    st.error('Username/password is incorrect')