import time
import streamlit as st
import pandas as pd
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go

# Set page config as the very first Streamlit command
st.set_page_config(
    page_title="GATE Exam Expert RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.config import settings
from src.logger import get_logger
from src.document_processor import process_uploaded_file, clean_temp_dir
from src.vector_store import add_documents, get_indexed_files, get_document_count, clear_database
from src.rag_chain import run_rag_chat
from src.evaluator import run_evaluation_suite, fetch_evaluation_dashboard_data

logger = get_logger(__name__)

# Custom Glassmorphic Premium CSS
st.markdown("""
<style>
    /* Dark theme overrides and body backgrounds */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(15, 18, 25) 0%, rgb(20, 24, 33) 90.1%);
        color: #E2E8F0;
    }
    
    /* Header styling */
    h1, h2, h3 {
        color: #F8FAFC !important;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
    }
    
    /* Glassmorphic cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
    }
    
    /* Custom metric card design */
    .metric-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        transition: transform 0.2s ease-in-out;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: rgba(99, 102, 241, 0.5);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #94A3B8;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 1.8rem;
        color: #6366F1;
        font-weight: 700;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.01);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Sidebar - System Status Panel
# ----------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/?size=100&id=t74kZ9F6f32e&format=png", width=60)
    st.markdown("## RAG Control Panel")
    st.markdown("---")
    
    # 1. API Configurations Checking (without exposing secret details)
    st.markdown("### Integration Status")
    
    if settings.is_groq_configured():
        st.success("🟢 Groq LLM Connected")
    else:
        st.error("🔴 Groq LLM Disconnected")
        st.info("Check `GROQ_API_KEY` in `.env`")
        
    if settings.is_langchain_configured() and settings.langchain_tracing_v2:
        st.success("🟢 LangSmith Tracing Active")
    else:
        st.warning("🟡 LangSmith Offline")
        st.caption("Add `LANGCHAIN_API_KEY` in `.env` to enable full evaluations & tracing dashboard.")
        
    st.markdown("---")
    
    # 2. Database statistics
    st.markdown("### Vector Index Stats")
    doc_count = get_document_count()
    indexed_files = get_indexed_files()
    num_files = len(indexed_files)
    
    st.markdown(f"**Loaded Chunks:** `{doc_count}`")
    st.markdown(f"**Uploaded Documents:** `{num_files}`")
    
    st.markdown("---")
    st.markdown("### Active Configuration")
    st.caption(f"**LLM:** `{settings.groq_model_name}`")
    st.caption(f"**Embeddings:** `HuggingFace (all-MiniLM-L6-v2)`")
    st.caption(f"**Reranker:** `CrossEncoder (ms-marco-MiniLM-L-6-v2)`")

# ----------------------------------------------------
# Application Layout & Tabs
# ----------------------------------------------------
st.title("🤖 GATE Exam Expert RAG Chatbot")
st.caption("Domain-specific RAG engine loaded with 50+ GATE reference documents, utilizing semantic reranking and LangSmith observability.")

tabs = st.tabs(["💬 Chat Workspace", "📂 Document Hub", "📈 Evaluation Center"])

# ----------------------------------------------------
# Tab 1: Chat Workspace
# ----------------------------------------------------
with tabs[0]:
    if not settings.is_groq_configured():
        st.warning("⚠️ **Groq API is not configured**. Please add a valid `GROQ_API_KEY` to your `.env` file to start chatting.")
    else:
        # Instructions for the user
        with st.expander("💡 **How to Use the GATE Expert Advisor**", expanded=False):
            st.markdown("""
            Welcome to your **GATE Exam Prep Advisor**! This system is pre-loaded with 50+ textbook-grade reference documents covering the entire GATE exam syllabus.
            
            **How to get started:**
            1. **Ask Technical Questions**: Query any concept, theorem, or formula from **Computer Science (TOC, DBMS, OS, Algorithms, Networks, COA), Electronics, Electrical, Mechanical, Engineering Mathematics, or General Aptitude**.
               * *Example: 'What is the difference between DFA and NFA?' or 'Explain the Routh-Hurwitz stability criterion.'*
            2. **Get Step-by-Step Explanations**: Ask how to solve analytical problems or use the virtual scientific calculator.
            3. **Study & Revision Strategies**: Ask for preparation timelines or tips for analyzing mock test performance.
            4. **Review Citations & Relevance**: Under every response, open the **View Cited Sources** tab to inspect the exact document sections referenced and their semantic relevance matching score!
            
            *Note: If you ask a question irrelevant to the GATE exam or its subjects, the assistant will politely guide you back to relevant GATE exam topics.*
            """)
            
        # Chat Session State Initialization
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []  # list of tuples (user, assistant)
        if "display_history" not in st.session_state:
            st.session_state.display_history = []  # list of dicts with role, content, and sources
            
        # Create a scrollable container with dynamic height based on conversation size (capped at 550px)
        if st.session_state.display_history:
            # Dynamic height: starts small and scales with the number of messages, up to 550px
            dynamic_height = min(180 + len(st.session_state.display_history) * 90, 550)
            chat_container = st.container(height=dynamic_height)
            
            # Display past messages inside the container
            with chat_container:
                for msg in st.session_state.display_history:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        
                        # Render sources if available
                        if msg.get("sources"):
                            with st.expander("📚 View Cited Sources", expanded=False):
                                for s in msg["sources"]:
                                    score_pct = s['relevance_score'] * 100
                                    st.markdown(f"**📄 Document:** `{s['source']}` (Chunk: {s['chunk_index']}) | **Relevance Score:** `{score_pct:.1f}%`")
                                    st.info(s['content'])
                                    st.markdown("---")

        # Chat Input (rendered outside and below the scrollable history)
        if prompt := st.chat_input("Ask a question about the loaded knowledge base..."):
            # Append user question to history
            st.session_state.display_history.append({"role": "user", "content": prompt})
            
            # Generate response with a clean loading spinner
            with st.spinner("🧠 Retrieving context and formulating response..."):
                try:
                    # Run conversational RAG pipeline
                    result = run_rag_chat(
                        query=prompt, 
                        chat_history=st.session_state.chat_history
                    )
                    
                    answer = result["answer"]
                    sources = result["sources"]
                    
                    # Save to Session State
                    st.session_state.chat_history.append(("user", result.get("standalone_query", prompt)))
                    st.session_state.chat_history.append(("assistant", answer))
                    
                    # Limit chat history depth to keep context window manageable
                    if len(st.session_state.chat_history) > 10:
                        st.session_state.chat_history = st.session_state.chat_history[-10:]
                        
                    st.session_state.display_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                    
                    # Log run ID to console for LangSmith matching
                    if result.get("run_id"):
                        logger.info(f"RAG execution tracked. LangSmith Run ID: {result['run_id']}")
                        
                except Exception as e:
                    logger.error(f"Error handling chat response: {e}")
                    st.error(f"Error formulating response: {e}")
            
            # Rerun to cleanly update the container layout and scroll to the bottom
            st.rerun()
                    
        # Option to clear chat
        if st.session_state.display_history:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.session_state.display_history = []
                st.rerun()

# ----------------------------------------------------
# Tab 2: Document Hub
# ----------------------------------------------------
with tabs[1]:
    st.markdown("### Ingest Knowledge Base")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload files (PDF, DOCX, TXT) to populate the RAG database",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="file_uploader"
        )
        
        chunk_size = st.slider("Chunk Size (Characters)", min_value=200, max_value=2000, value=1000, step=100)
        chunk_overlap = st.slider("Chunk Overlap (Characters)", min_value=0, max_value=500, value=200, step=50)
        
        if st.button("🚀 Process & Index Documents"):
            if not uploaded_files:
                st.warning("Please upload one or more files first.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                success_count = 0
                total_files = len(uploaded_files)
                
                all_chunks = []
                
                for idx, u_file in enumerate(uploaded_files):
                    status_text.markdown(f"Reading `{u_file.name}`...")
                    try:
                        file_bytes = u_file.read()
                        # Extract chunks
                        chunks = process_uploaded_file(
                            file_name=u_file.name,
                            file_bytes=file_bytes,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap
                        )
                        all_chunks.extend(chunks)
                        success_count += 1
                    except Exception as e:
                        st.error(f"Error parsing `{u_file.name}`: {e}")
                        
                    progress_bar.progress(int((idx + 1) / total_files * 50)) # first 50% for processing
                
                # Ingest to Chroma
                if all_chunks:
                    status_text.markdown(f"Writing {len(all_chunks)} chunks to vector database...")
                    db_success = add_documents(all_chunks)
                    if db_success:
                        status_text.markdown("Indexing successfully completed!")
                        st.success(f"Successfully processed {success_count}/{total_files} files into ChromaDB vector database!")
                    else:
                        st.error("Failed to commit chunks to vector database.")
                else:
                    st.error("No valid text chunks were extracted from the uploaded files.")
                    
                progress_bar.progress(100)
                clean_temp_dir()
                time.sleep(1)
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Database Maintenance")
        st.caption("WARNING: Wiping the database is irreversible. All indexes will be deleted.")
        
        if st.button("🗑️ Wipe Vector Database"):
            with st.spinner("Deleting database collections..."):
                if clear_database():
                    st.success("Vector Database has been cleared and re-initialized.")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Failed to wipe database directories.")
        st.markdown("</div>", unsafe_allow_html=True)



# ----------------------------------------------------
# Tab 3: Evaluation Center
# ----------------------------------------------------
with tabs[2]:
    st.markdown("### LangSmith Metrics & Evaluation Dashboard")
    st.caption("Observability and scoring dashboard integrated directly with LangSmith traces.")
    
    if not settings.is_langchain_configured():
        st.warning("⚠️ **LangSmith credentials are not configured**. Please set `LANGCHAIN_API_KEY` and enable `LANGCHAIN_TRACING_V2=true` in your `.env` file to trigger evaluation runs and view the metrics dashboard.")
    elif doc_count == 0:
        st.info("⚠️ Please upload and index documents in the **Document Hub** first before running evaluations.")
    else:
        col_ctrl, col_desc = st.columns([1, 2])
        
        with col_ctrl:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("#### Evaluation Suite Controls")
            num_test_cases = st.slider("Test Dataset Size (Questions)", min_value=3, max_value=20, value=5, step=1)
            
            if st.button("📊 Run Evaluation Suite"):
                with st.spinner("Generating synthetic questions & running LangSmith evaluators..."):
                    eval_results = run_evaluation_suite(num_test_cases=num_test_cases)
                    
                    if "error" in eval_results:
                        st.error(eval_results["error"])
                    else:
                        st.success("Evaluation suite executed successfully!")
                        st.markdown(f"🔗 **[Open in LangSmith]({eval_results['project_url']})**")
                        st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_desc:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("#### Metrics Explained")
            st.markdown("""
            - **Hit Rate**: % of runs where the correct document context was retrieved in top K.
            - **MRR (Mean Reciprocal Rank)**: Quality of retrieval rank (higher score means correct content was closer to first place).
            - **Context Recall**: Measures if the retrieved documents contain all information needed to answer the question.
            - **Faithfulness**: Grade of LLM hallucinations. Score is 1.0 if answer is 100% grounded in retrieved contexts.
            - **Relevance**: Measures how relevant the LLM answer is directly to the user question.
            - **Correctness**: Compares LLM answer accuracy against synthetic ground truth answer.
            """)
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Metrics Visualizations
        st.markdown("### Evaluation Run History")
        df_history = fetch_evaluation_dashboard_data()
        
        if not df_history.empty:
            # Display current metrics cards from the latest run
            latest_run = df_history.iloc[-1]
            st.markdown("#### Latest Run Scores")
            
            m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)
            
            with m_col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>Hit Rate</div>
                    <div class='metric-value'>{latest_run['Hit Rate']*100:.0f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m_col2:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>MRR</div>
                    <div class='metric-value'>{latest_run['MRR']:.2f}</div>
                </div>
                """, unsafe_allow_html=True)
            with m_col3:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>Context Recall</div>
                    <div class='metric-value'>{latest_run['Context Recall']*100:.0f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m_col4:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>Faithfulness</div>
                    <div class='metric-value'>{latest_run['Faithfulness']*100:.0f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m_col5:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>Relevance</div>
                    <div class='metric-value'>{latest_run['Relevance']*100:.0f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m_col6:
                st.markdown(f"""
                <div class='metric-card'>
                    <div class='metric-title'>Correctness</div>
                    <div class='metric-value'>{latest_run['Correctness']*100:.0f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Interactive Plotly Chart
            fig = go.Figure()
            
            # Add line traces for each metric
            fig.add_trace(go.Scatter(x=df_history['Date'], y=df_history['Hit Rate'], name='Hit Rate', mode='lines+markers', line=dict(width=3)))
            fig.add_trace(go.Scatter(x=df_history['Date'], y=df_history['MRR'], name='MRR', mode='lines+markers', line=dict(width=2)))
            fig.add_trace(go.Scatter(x=df_history['Date'], y=df_history['Context Recall'], name='Context Recall', mode='lines+markers'))
            fig.add_trace(go.Scatter(x=df_history['Date'], y=df_history['Faithfulness'], name='Faithfulness', mode='lines+markers', line=dict(dash='dash')))
            fig.add_trace(go.Scatter(x=df_history['Date'], y=df_history['Relevance'], name='Relevance', mode='lines+markers', line=dict(dash='dot')))
            fig.add_trace(go.Scatter(x=df_history['Date'], y=df_history['Correctness'], name='Correctness', mode='lines+markers'))
            
            fig.update_layout(
                title='Evaluation Metrics Trend Over Time',
                xaxis_title='Date & Time',
                yaxis_title='Score (0.0 to 1.0)',
                yaxis=dict(range=[0, 1.05]),
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=40, r=40, t=40, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Historical Runs Table
            st.markdown("#### Run Details")
            st.dataframe(
                df_history.drop(columns=["Project"]),
                use_container_width=True,
                column_config={
                    "Date": st.column_config.TextColumn("Run Date"),
                    "Hit Rate": st.column_config.NumberColumn("Hit Rate", format="%.2f"),
                    "MRR": st.column_config.NumberColumn("MRR", format="%.2f"),
                    "Context Recall": st.column_config.NumberColumn("Context Recall", format="%.2f"),
                    "Faithfulness": st.column_config.NumberColumn("Faithfulness", format="%.2f"),
                    "Relevance": st.column_config.NumberColumn("Relevance", format="%.2f"),
                    "Correctness": st.column_config.NumberColumn("Correctness", format="%.2f"),
                    "Runs": st.column_config.NumberColumn("Test Count"),
                    "Url": st.column_config.LinkColumn("LangSmith Trace Link", display_text="Inspect Trace")
                }
            )
        else:
            st.info("No evaluation run history found for project " + settings.langchain_project + ". Click 'Run Evaluation Suite' to initialize metrics.")
