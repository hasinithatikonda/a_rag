import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path)

class Settings:
    """
    Application settings loaded from environment variables or Streamlit secrets.
    """
    def __init__(self):
        # Check for Streamlit secrets if running inside Streamlit Cloud
        st_secrets = {}
        try:
            import streamlit as st
            if hasattr(st, "secrets") and st.secrets:
                st_secrets = st.secrets
        except Exception:
            pass

        def get_secret(key: str, default: str = "") -> str:
            # Check environment (os.environ, .env, or Render variables)
            val = os.getenv(key)
            if val is not None:
                return val
            # Fallback to Streamlit Secrets
            if key in st_secrets:
                return str(st_secrets[key])
            return default

        # API Keys
        self.groq_api_key = get_secret("GROQ_API_KEY")
        self.langchain_api_key = get_secret("LANGCHAIN_API_KEY")
        
        # LangChain Tracing
        self.langchain_tracing_v2 = get_secret("LANGCHAIN_TRACING_V2", "false").lower() == "true"
        self.langchain_project = get_secret("LANGCHAIN_PROJECT", "gate-exam-rag-chatbot")
        
        # Model Configurations
        self.embedding_model_name = get_secret("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
        self.rerank_model_name = get_secret("RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.groq_model_name = get_secret("GROQ_MODEL_NAME", "meta-llama/llama-4-scout-17b-16e-instruct")
        
        # ChromaDB Settings
        self.chroma_persist_dir = get_secret("CHROMA_PERSIST_DIR", "./chroma_db")
        self.chroma_collection_name = get_secret("CHROMA_COLLECTION_NAME", "advanced_rag_collection")

    def is_groq_configured(self) -> bool:
        return bool(self.groq_api_key) and self.groq_api_key != "your_groq_api_key_here"

    def is_langchain_configured(self) -> bool:
        return bool(self.langchain_api_key) and self.langchain_api_key != "your_langchain_api_key_here"

    def setup_langchain_env(self):
        """
        Dynamically sets environment variables for LangChain/LangSmith tracing.
        """
        if self.is_langchain_configured() and self.langchain_tracing_v2:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_API_KEY"] = self.langchain_api_key
            os.environ["LANGCHAIN_PROJECT"] = self.langchain_project
        else:
            # Explicitly disable to avoid warnings
            os.environ["LANGCHAIN_TRACING_V2"] = "false"

# Global settings instance
settings = Settings()
