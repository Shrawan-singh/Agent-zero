import os
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# ==============================================================================
# 🎨 UI CONFIGURATION (PERMANENT DARK MODE)
# ==============================================================================
st.set_page_config(page_title="Agent Zero", page_icon="🤖", layout="centered")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "search_count" not in st.session_state:
    st.session_state.search_count = 0
if "code_count" not in st.session_state:
    st.session_state.code_count = 0
if "answer_count" not in st.session_state:
    st.session_state.answer_count = 0
if "response_times" not in st.session_state:
    st.session_state.response_times = []

# Fixed Dark Palette (CRED Style)
colors = {
    "bg": "#0e1117",
    "card_bg": "rgba(22, 27, 34, 0.85)",
    "border": "rgba(0, 255, 195, 0.15)",
    "accent": "#00ffc3",
    "text": "#ffffff",
    "subtext": "#a8b8d8",
    "grid": "rgba(255, 255, 255, 0.02)",
    "input_bg": "#1e2837" # <--- CHANGED: Dark background for input
}

st.markdown(f"""
<style>
    /* IMPORT FONT */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');

    /* GLOBAL STYLES */
    html, body, [class*="css"] {{
        font-family: 'Space Grotesk', sans-serif;
        color: {colors['text']} !important;
        background-color: {colors['bg']} !important;
    }}
    
    /* Force all text elements to white */
    p, span, div, label, h1, h2, h3, h4, h5, h6, li, a {{
        color: {colors['text']} !important;
    }}
    
    /* BACKGROUND GRID */
    .stApp {{
        background-color: {colors['bg']} !important;
        background-image: 
            linear-gradient({colors['grid']} 1px, transparent 1px),
            linear-gradient(90deg, {colors['grid']} 1px, transparent 1px);
        background-size: 40px 40px;
    }}

    /* --- HERO SECTION STYLES --- */
    .hero-container {{
        text-align: center;
        padding: 40px 20px;
        animation: fadeIn 0.8s ease-out;
        background-color: transparent !important;
    }}
    
    .hero-title {{
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 10px;
        background: linear-gradient(90deg, {colors['text']}, {colors['accent']});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 20px {colors['accent']}40;
    }}
    
    .hero-subtitle {{
        color: {colors['subtext']} !important;
        font-size: 1.1rem;
        margin-bottom: 40px;
    }}
    
    .feature-card {{
        background: {colors['card_bg']} !important;
        border: 1px solid {colors['border']};
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        transition: transform 0.3s ease, border-color 0.3s ease;
        height: 100%;
        cursor: pointer;
        backdrop-filter: blur(10px);
    }}
    
    .feature-card h3, .feature-card p {{
        color: {colors['text']} !important;
    }}
    
    .feature-card:hover {{
        transform: translateY(-5px);
        border-color: {colors['accent']};
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }}

    /* GLASSMORPHISM CARDS */
    .glass-card {{
        background: {colors['card_bg']} !important;
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid {colors['border']};
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25);
        color: {colors['text']} !important;
    }}
    
    .glass-card * {{
        color: {colors['text']} !important;
    }}
    
    /* PULSING STATUS DOT */
    .status-dot {{
        height: 10px;
        width: 10px;
        background-color: {colors['accent']};
        border-radius: 50%;
        display: inline-block;
        margin-right: 10px;
        box-shadow: 0 0 10px {colors['accent']};
        animation: pulse 2s infinite;
    }}

    @keyframes pulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(0, 255, 195, 0.7); }}
        70% {{ box-shadow: 0 0 0 10px rgba(0, 255, 195, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(0, 255, 195, 0); }}
    }}
    
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    /* TITLE STYLING */
    .neon-title {{
        background: linear-gradient(90deg, {colors['text']}, {colors['accent']});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        text-shadow: 0 2px 10px {colors['accent']}40;
    }}

    /* --- CHAT INPUT BAR --- */
    
    /* Fix ALL bottom container backgrounds */
    .stBottom {{
        background-color: {colors['bg']} !important;
    }}
    
    .stBottom > div {{
        background-color: {colors['bg']} !important;
    }}
    
    [data-testid="stBottom"] {{
        background-color: {colors['bg']} !important;
    }}
    
    [data-testid="stChatInputContainer"] {{
        background-color: {colors['bg']} !important;
    }}
    
    [data-testid="stChatInput"] {{
        background-color: transparent !important;
    }}
    
    [data-testid="stChatInput"] > div {{
        background-color: {colors['input_bg']} !important;
        border: 1px solid {colors['border']} !important;
        border-radius: 20px !important;
        color: {colors['text']} !important;
    }}
    
    div[data-testid="stChatInput"] textarea {{
        background-color: transparent !important;
        color: {colors['text']} !important;
        caret-color: {colors['accent']} !important;
    }}
    
    div[data-testid="stChatInput"] textarea::placeholder {{
        color: {colors['subtext']} !important;
    }}
    
    div[data-testid="stChatInput"] button {{
        color: {colors['accent']} !important;
    }}

    /* --- SIDEBAR STYLING --- */
    section[data-testid="stSidebar"] {{
        background-color: {colors['bg']} !important;
    }}
    
    section[data-testid="stSidebar"] * {{
        color: {colors['text']} !important;
    }}
    
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {{
        color: {colors['text']} !important;
    }}

    /* CODE BLOCKS */
    code {{
        background: rgba(0, 255, 195, 0.08) !important;
        color: {colors['accent']} !important;
        padding: 2px 6px !important;
        border-radius: 6px !important;
    }}
    
    pre {{
        background: rgba(10, 20, 30, 0.5) !important;
        border-left: 3px solid {colors['accent']} !important;
    }}

    /* CHAT MESSAGES */
    .stChatMessage {{
        background: {colors['input_bg']} !important;
        border: 1px solid {colors['border']} !important;
        border-radius: 16px;
    }}
    
    .stChatMessage p, .stChatMessage span, .stChatMessage div {{
        color: {colors['text']} !important;
    }}

    /* METRIC CARDS */
    .metric-card {{
        background: {colors['input_bg']} !important;
        border: 1px solid {colors['border']};
        border-radius: 12px;
        padding: 12px;
        margin: 8px 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}
    
    .metric-card * {{
        color: {colors['text']} !important;
    }}
    
    /* BUTTONS */
    button {{
        background: {colors['input_bg']} !important;
        color: {colors['text']} !important;
        border: 1px solid {colors['border']} !important;
        border-radius: 12px !important;
        transition: all 0.2s ease !important;
    }}
    
    button:hover {{
        background: {colors['card_bg']} !important;
        border-color: {colors['accent']} !important;
        box-shadow: 0 0 15px {colors['accent']}30 !important;
    }}
    
    /* TIMER BADGE */
    .timer-badge {{
        background: {colors['accent']}15;
        color: {colors['accent']};
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.75em;
        font-weight: 600;
        display: inline-block;
        margin-left: 8px;
    }}
    
    /* HIDE STREAMLIT ELEMENTS */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 🧠 BACKEND LOGIC
# ==============================================================================

llm = ChatGroq(
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)
os.environ["SERPER_API_KEY"] = os.getenv("SERPER_API_KEY")
serper = GoogleSerperAPIWrapper()

def router_agent(query):
    router_prompt = ChatPromptTemplate.from_template(
        """Analyze this question: '{question}'
        Return ONLY ONE word: SEARCH, CODE, or ANSWER."""
    )
    chain = router_prompt | llm | StrOutputParser()
    return chain.invoke({"question": query}).strip().upper()

# ==============================================================================
# 🖥️ MAIN UI
# ==============================================================================

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 📊 Analytics")
    avg_time = sum(st.session_state.response_times) / len(st.session_state.response_times) if st.session_state.response_times else 0
    
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-card">
            <span>🔍 Searches</span>
            <span style="color: {colors['accent']}; font-weight: bold;">{st.session_state.search_count}</span>
        </div>
        <div class="metric-card">
            <span>💻 Code Gen</span>
            <span style="color: {colors['accent']}; font-weight: bold;">{st.session_state.code_count}</span>
        </div>
        <div class="metric-card">
            <span>🧠 Answers</span>
            <span style="color: {colors['accent']}; font-weight: bold;">{st.session_state.answer_count}</span>
        </div>
        <div class="metric-card">
            <span>⚡ Avg Time</span>
            <span style="color: {colors['accent']}; font-weight: bold;">{avg_time:.2f}s</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### ⚙️ Controls")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.search_count = 0
        st.session_state.code_count = 0
        st.session_state.answer_count = 0
        st.session_state.response_times = []
        st.rerun()
    
    if st.button("💾 Download Chat", use_container_width=True):
        chat_export = "\n\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in st.session_state.messages])
        st.download_button(label="📥 Download TXT", data=chat_export, file_name=f"agent_zero_{time.strftime('%Y%m%d_%H%M%S')}.txt", mime="text/plain")

# --------------------------------------------------------------------------------
# 🦸 HERO SECTION (LANDING PAGE)
# --------------------------------------------------------------------------------
if not st.session_state.messages:
    # 1. Show Big Title
    st.markdown(f"""
    <div class="hero-container">
        <div class="hero-title">AGENT ZERO</div>
        <div class="hero-subtitle">Your Intelligent Multi-Modal Assistant</div>
    </div>
    """, unsafe_allow_html=True)
    
    # 2. Show 3 Feature Cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="feature-card">
            <h3 style="margin:0">🔍</h3>
            <p style="font-weight:bold; margin: 10px 0 5px;">Web Search</p>
            <p style="font-size: 0.8em; opacity: 0.7; margin:0;">Real-time Google data</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Try: 'AI News'", use_container_width=True, key="btn_search"):
            st.session_state.messages.append({"role": "user", "content": "What is the latest AI news?"})
            st.rerun()

    with col2:
        st.markdown(f"""
        <div class="feature-card">
            <h3 style="margin:0">💻</h3>
            <p style="font-weight:bold; margin: 10px 0 5px;">Code Gen</p>
            <p style="font-size: 0.8em; opacity: 0.7; margin:0;">Python, JS, C++</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Try: 'Python Game'", use_container_width=True, key="btn_code"):
            st.session_state.messages.append({"role": "user", "content": "Write a Python Snake game"})
            st.rerun()

    with col3:
        st.markdown(f"""
        <div class="feature-card">
            <h3 style="margin:0">🧠</h3>
            <p style="font-weight:bold; margin: 10px 0 5px;">Analysis</p>
            <p style="font-size: 0.8em; opacity: 0.7; margin:0;">Deep reasoning</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Try: 'Quantum Phys'", use_container_width=True, key="btn_explain"):
            st.session_state.messages.append({"role": "user", "content": "Explain quantum physics simply"})
            st.rerun()

# --------------------------------------------------------------------------------
# 💬 CHAT INTERFACE
# --------------------------------------------------------------------------------
else:
    # Small Header
    st.markdown(f"<h3 style='text-align: center; margin-bottom: 20px;'><span class='neon-title'>AGENT ZERO</span></h3>", unsafe_allow_html=True)
    
    # Chat History
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Assistant Action Buttons
            if message["role"] == "assistant":
                col1, col2 = st.columns([1, 8])
                with col1:
                    if st.button("📋", key=f"copy_{idx}", help="Copy response"):
                        st.code(message["content"], language="text")
                # Show timer if available
                if "time" in message:
                    st.markdown(f'<span class="timer-badge">⚡ {message["time"]:.2f}s</span>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------
# ⚙️ LOGIC PROCESSOR (BUG FIX: Prevent Double Rendering)
# --------------------------------------------------------------------------------

prompt = None
display_user_msg = False # Control flag for double rendering issue

# 1. Capture Typed Input
if chat_input := st.chat_input("Enter command or query..."):
    prompt = chat_input
    st.session_state.messages.append({"role": "user", "content": prompt})
    display_user_msg = True # If typed, we must display it manually this run

# 2. Check for Button Clicks (History has user msg, but no assistant response yet)
elif st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    prompt = st.session_state.messages[-1]["content"]
    display_user_msg = False # If from history/button, the loop above already showed it!

# 3. Process
if prompt:
    
    # Force rerun if just clicked a button (removes Hero section cleanly)
    if len(st.session_state.messages) == 1 and not chat_input:
        st.rerun()

    # Only show user message if it came from the input box this specific run
    if display_user_msg:
        with st.chat_message("user"):
            st.markdown(prompt)

    # --- AGENT EXECUTION ---
    with st.chat_message("assistant"):
        start_time = time.time()
        status_placeholder = st.empty()
        
        # Phase 1: Routing
        status_placeholder.markdown(f"""
        <div class="glass-card">
            <span class="status-dot"></span>
            <span style="font-weight: 600;">NEURAL ENGINE:</span> Analyzing intent...
        </div>
        """, unsafe_allow_html=True)
        
        action = router_agent(prompt)
        
        # Update Stats
        if action == "SEARCH":
            st.session_state.search_count += 1
        elif action == "CODE":
            st.session_state.code_count += 1
        else:
            st.session_state.answer_count += 1

        # Phase 2: Execution
        if action == "SEARCH":
            status_placeholder.markdown(f"""
            <div class="glass-card">
                <span class="status-dot" style="background: #a78bfa; box-shadow: 0 0 10px #a78bfa;"></span>
                <span style="font-weight: 600;">AGENT:</span> Searching Web...
            </div>
            """, unsafe_allow_html=True)
            
            search_gen_prompt = ChatPromptTemplate.from_template("Generate a Google search query for: {question}. Return ONLY the query string.")
            search_query = (search_gen_prompt | llm | StrOutputParser()).invoke({"question": prompt})
            web_results = serper.run(search_query)

        elif action == "CODE":
            status_placeholder.markdown(f"""
            <div class="glass-card">
                <span class="status-dot" style="background: #f472b6; box-shadow: 0 0 10px #f472b6;"></span>
                <span style="font-weight: 600;">DEV MODE:</span> Writing Python...
            </div>
            """, unsafe_allow_html=True)
            web_results = "CODE_MODE"
        
        else:
            status_placeholder.markdown(f"""
            <div class="glass-card">
                <span class="status-dot" style="background: #60a5fa; box-shadow: 0 0 10px #60a5fa;"></span>
                <span style="font-weight: 600;">THINKING:</span> Analyzing...
            </div>
            """, unsafe_allow_html=True)
            web_results = "GENERAL_MODE"

        # Phase 3: Generation
        if action == "CODE":
            sys_prompt = "You are a Senior Python Dev. Write clean, optimized code for: {question}. Output ONLY markdown."
        else:
            sys_prompt = "You are Agent Zero. Answer using context: {web_results}. Question: {question}"

        # Streaming Response
        chain = ChatPromptTemplate.from_template(sys_prompt) | llm | StrOutputParser()
        full_response = ""
        
        status_placeholder.empty()
        message_placeholder = st.empty()
        
        for chunk in chain.stream({"web_results": web_results, "question": prompt}):
            full_response += chunk
            message_placeholder.markdown(full_response + "▌")
        
        message_placeholder.markdown(full_response)
        
        # Calculate Time & Save
        end_time = time.time()
        response_time = end_time - start_time
        st.session_state.response_times.append(response_time)
        
        st.markdown(f'<div class="timer-badge">✓ {response_time:.2f}s</div>', unsafe_allow_html=True)
        
        st.session_state.messages.append({
            "role": "assistant", 
            "content": full_response,
            "time": response_time
        })