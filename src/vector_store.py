import os
import shutil
import time
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import settings
from src.logger import get_logger

logger = get_logger(__name__)

# Global variable to cache the vector store instance
_vector_store: Optional[Chroma] = None
_embeddings: Optional[HuggingFaceEmbeddings] = None

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Initializes and caches the local HuggingFace embeddings model.
    """
    global _embeddings
    if _embeddings is None:
        logger.info(f"Initializing HuggingFace Embeddings model: {settings.embedding_model_name}...")
        try:
            _embeddings = HuggingFaceEmbeddings(
                model_name=settings.embedding_model_name,
                model_kwargs={"device": "cpu"}, # Force CPU for local simplicity and consistency
                encode_kwargs={"normalize_embeddings": True}
            )
            logger.info("Embeddings model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load HuggingFace Embeddings: {e}")
            raise e
    return _embeddings

def get_vector_store() -> Chroma:
    """
    Initializes and returns the persistent Chroma DB vector store.
    """
    global _vector_store
    if _vector_store is None:
        embeddings = get_embeddings()
        logger.info(f"Initializing persistent ChromaDB at {settings.chroma_persist_dir}...")
        try:
            _vector_store = Chroma(
                collection_name=settings.chroma_collection_name,
                embedding_function=embeddings,
                persist_directory=settings.chroma_persist_dir
            )
            logger.info("ChromaDB initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise e
    return _vector_store

def add_documents(documents: List[Document]) -> bool:
    """
    Adds a list of document chunks to the Chroma DB.
    """
    if not documents:
        return False
    try:
        vector_store = get_vector_store()
        # Chroma client handles batches automatically, but let's log progress
        logger.info(f"Indexing {len(documents)} document chunks into ChromaDB...")
        vector_store.add_documents(documents)
        logger.info("Indexing completed successfully.")
        return True
    except Exception as e:
        logger.error(f"Error adding documents to ChromaDB: {e}")
        return False

def similarity_search(query: str, k: int = 10) -> List[Document]:
    """
    Performs standard similarity search on ChromaDB.
    """
    try:
        vector_store = get_vector_store()
        logger.info(f"Performing similarity search for query: '{query}' (top_k={k})")
        results = vector_store.similarity_search(query, k=k)
        return results
    except Exception as e:
        logger.error(f"Error performing similarity search: {e}")
        return []

def get_indexed_files() -> List[Dict[str, Any]]:
    """
    Fetches details of all indexed files from Chroma DB metadata.
    
    Returns:
        List[Dict[str, Any]]: A list of dictionaries, each containing:
            - name: string (filename)
            - chunk_count: int
            - file_type: string
            - upload_time: float (timestamp)
    """
    try:
        vector_store = get_vector_store()
        # Retrieve all documents' metadata directly from Chroma
        # We call .get() without ids or where filters to get everything
        data = vector_store.get()
        metadatas = data.get("metadatas", [])
        
        if not metadatas:
            return []
            
        files_map = {}
        for meta in metadatas:
            if not meta:
                continue
            source = meta.get("source", "Unknown Document")
            if source not in files_map:
                files_map[source] = {
                    "name": source,
                    "chunk_count": 0,
                    "file_type": meta.get("file_type", "unknown"),
                    "upload_time": meta.get("upload_timestamp", time.time())
                }
            files_map[source]["chunk_count"] += 1
            
        # Sort files by upload time (newest first)
        sorted_files = sorted(
            files_map.values(), 
            key=lambda x: x.get("upload_time", 0), 
            reverse=True
        )
        return sorted_files
    except Exception as e:
        logger.error(f"Error fetching indexed files: {e}")
        return []

def get_document_count() -> int:
    """
    Returns the total number of document chunks in the vector database.
    """
    try:
        vector_store = get_vector_store()
        data = vector_store.get()
        return len(data.get("ids", []))
    except Exception as e:
        logger.error(f"Error counting documents in ChromaDB: {e}")
        return 0

def clear_database() -> bool:
    """
    Deletes the ChromaDB collection and wipes the persistent directory.
    """
    global _vector_store
    try:
        logger.info("Clearing ChromaDB database...")
        # Reset cached instance
        _vector_store = None
        
        # Delete persist directory if it exists
        if os.path.exists(settings.chroma_persist_dir):
            shutil.rmtree(settings.chroma_persist_dir)
            logger.info("ChromaDB directory deleted successfully.")
            
        # Re-initialize vector store
        get_vector_store()
        return True
    except Exception as e:
        logger.error(f"Error clearing ChromaDB database: {e}")
        return False
