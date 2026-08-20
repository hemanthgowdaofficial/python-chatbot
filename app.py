"""
====================================================================================================
PYTHON QA CHATBOT - FRONTEND USER INTERFACE (STREAMLIT)
====================================================================================================
Frontend Presentation Layer decoupled from the Backend Engine.
Imports services, models, and analytics from backend.py.
====================================================================================================
"""

import streamlit as st
import time
from backend import get_backend_service, QueryResponse

# ==================================================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==================================================================================================

st.set_page_config(
    page_title="Python QA Chatbot",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern visual design
st.markdown("""
<style>
    /* Main titles and headers */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #3b82f6;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748b;
        margin-bottom: 1.2rem;
    }
    /* Badges */
    .badge-confidence {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: #dbeafe;
        color: #1e40af;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .badge-latency {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: #f1f5f9;
        color: #475569;
        margin-bottom: 0.5rem;
    }
    .badge-category {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: #fef3c7;
        color: #92400e;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    /* Stat cards */
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #2563eb;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================================================================
# 2. STATE MANAGEMENT & BACKEND SERVICE SINGLETON
# ==================================================================================================

# Initialize backend service singleton
service = get_backend_service()

# Session state initialization
if "session_id" not in st.session_state:
    st.session_state.session_id = "streamlit_session_1"

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 **Hello! I am your Personal Python QA Chatbot.**\n\nAsk me any question regarding Python syntax, data types, OOP, functions, concurrency, or interview questions!",
            "code": "",
            "confidence": 1.0,
            "category": "Welcome",
            "latency": 0.0
        }
    ]


# ==================================================================================================
# 3. SIDEBAR CONTROLS & SPECIFICATIONS
# ==================================================================================================

with st.sidebar:
    st.title("🐍 Python QA Chatbot")
    st.caption("Enterprise NLP Natural Language Engine")

    st.markdown("---")
    st.subheader("📋 System Specifications")
    health = service.health_check()
    st.markdown(
        f"- **Architecture**: Modular Service Layer\n"
        f"- **Retrieval**: TF-IDF + Jaccard Hybrid\n"
        f"- **Knowledge Base**: {health['knowledge_base_size']} Topics ({health['categories_count']} Categories)\n"
        f"- **Vocabulary Size**: {health['nlp_vocab_size']} Normalized Tokens\n"
        f"- **Status**: 🟢 `{health['status'].upper()}`"
    )

    st.markdown("---")
    st.subheader("📊 Live Backend Analytics")
    analytics = service.get_analytics()
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{analytics['total_queries']}</div>
            <div class="metric-label">Queries</div>
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{analytics['average_latency_ms']:.1f}ms</div>
            <div class="metric-label">Avg Latency</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📚 Knowledge Base Topics")
    all_categories = service.get_categories()
    selected_category = st.selectbox("Filter Topics:", ["All Topics"] + all_categories)

    filtered_items = service.get_knowledge_items(selected_category)
    with st.expander(f"Explore Topics ({len(filtered_items)})", expanded=False):
        for item in filtered_items:
            diff_badge = f"[{item.get('difficulty', 'Intermediate')}]"
            st.markdown(f"**• {item['question']}** `{diff_badge}`")

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        service.clear_session(st.session_state.session_id)
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chat history cleared. How can I help you with Python today?",
                "code": "",
                "confidence": 1.0,
                "category": "Welcome",
                "latency": 0.0
            }
        ]
        st.rerun()


# ==================================================================================================
# 4. MAIN CHAT AREA
# ==================================================================================================

st.markdown('<div class="main-header">🐍 Python Programming QA Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask questions in plain English to get concise explanations and code snippets.</div>', unsafe_allow_html=True)

# Quick Suggestion Chips
st.markdown("##### 💡 Suggested Topics:")
col1, col2, col3, col4 = st.columns(4)
with col1:
    if st.button("📌 List vs Tuple", use_container_width=True):
        st.session_state.temp_prompt = "What is the difference between a list and a tuple?"
with col2:
    if st.button("⚡ How Decorators Work", use_container_width=True):
        st.session_state.temp_prompt = "How do decorators work in Python?"
with col3:
    if st.button("🔄 *args and **kwargs", use_container_width=True):
        st.session_state.temp_prompt = "What are *args and **kwargs in Python functions?"
with col4:
    if st.button("🚀 Python GIL Explained", use_container_width=True):
        st.session_state.temp_prompt = "What is the Global Interpreter Lock (GIL) in Python?"

st.markdown("---")

# Render Message History
for msg in st.session_state.messages:
    avatar_icon = "🧑‍💻" if msg["role"] == "user" else "🐍"
    with st.chat_message(msg["role"], avatar=avatar_icon):
        # Render assistant metadata badges
        if msg["role"] == "assistant":
            badges_html = ""
            if msg.get("category") and msg["category"] not in ("Welcome", "Conversation"):
                badges_html += f'<span class="badge-category">{msg["category"]}</span>'
            if msg.get("confidence") is not None and msg["confidence"] < 1.0:
                conf_pct = int(msg["confidence"] * 100)
                badges_html += f'<span class="badge-confidence">Confidence: {conf_pct}%</span>'
            if msg.get("latency") and msg["latency"] > 0:
                badges_html += f'<span class="badge-latency">⚡ {msg["latency"]}ms</span>'
            
            if badges_html:
                st.markdown(badges_html, unsafe_allow_html=True)

        st.markdown(msg["content"])

        if msg.get("code"):
            st.code(msg["code"], language="python")


# ==================================================================================================
# 5. USER INPUT HANDLING & INFERENCE
# ==================================================================================================

# Check if a chip button was clicked
user_query = st.chat_input("Ask a Python question (e.g., 'What is a generator?', 'How does memory management work?')...")

if "temp_prompt" in st.session_state and st.session_state.temp_prompt:
    user_query = st.session_state.temp_prompt
    st.session_state.temp_prompt = None

if user_query:
    # 1. Add user query to chat history
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_query)

    # 2. Call backend service for processing
    response: QueryResponse = service.process_query(
        user_query=user_query,
        session_id=st.session_state.session_id
    )

    # 3. Format response content
    if response.type == "match":
        bot_text = response.answer
        bot_code = response.code_example or ""
        # If suggestions exist, append subtle related topics
        if response.suggestions:
            sugg_str = "\n".join([f"- *{s}*" for s in response.suggestions])
            bot_text += f"\n\n**Related Questions:**\n{sugg_str}"
    elif response.type == "fallback":
        sugg_str = "\n".join([f"- **{s}**" for s in response.suggestions])
        bot_text = f"{response.answer}\n\n{sugg_str}"
        bot_code = ""
    else:
        bot_text = response.answer
        bot_code = response.code_example or ""

    # 4. Save to session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": bot_text,
        "code": bot_code,
        "confidence": response.confidence,
        "category": response.category,
        "latency": response.response_time_ms
    })

    # 5. Render assistant response immediately
    with st.chat_message("assistant", avatar="🐍"):
        badges_html = ""
        if response.category and response.category not in ("Welcome", "Conversation"):
            badges_html += f'<span class="badge-category">{response.category}</span>'
        if response.confidence < 1.0:
            conf_pct = int(response.confidence * 100)
            badges_html += f'<span class="badge-confidence">Confidence: {conf_pct}%</span>'
        if response.response_time_ms > 0:
            badges_html += f'<span class="badge-latency">⚡ {response.response_time_ms}ms</span>'

        if badges_html:
            st.markdown(badges_html, unsafe_allow_html=True)

        st.markdown(bot_text)
        if bot_code:
            st.code(bot_code, language="python")
