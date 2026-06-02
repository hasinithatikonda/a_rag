import os
import time
from src.config import settings
from src.logger import get_logger
from src.document_processor import process_uploaded_file, clean_temp_dir
from src.vector_store import add_documents, get_indexed_files, get_document_count, clear_database, similarity_search
from src.reranker import rerank_documents
from src.rag_chain import run_rag_chat

logger = get_logger("test_runner")

def test_pipeline():
    logger.info("=== Starting Advanced RAG Chatbot Verification Tests ===")
    
    # 1. Clear database to start clean
    logger.info("Resetting test database...")
    clear_database()
    assert get_document_count() == 0, "Database should be empty after clear"
    logger.info("✅ Database cleared successfully.")
    
    # 2. Test File Processing & Ingestion
    logger.info("Testing file processing...")
    test_content = (
        "Project Antigravity is a secret engineering initiative led by Google DeepMind's Advanced Agentic Coding team.\n"
        "Its primary goal is to build autonomous, state-of-the-art software engineering agents.\n"
        "The project team consists of engineers, research scientists, and product managers specializing in LLMs.\n"
        "They utilize a combination of reinforcement learning, code generation, and program synthesis to achieve this."
    )
    test_filename = "antigravity_brief.txt"
    test_bytes = test_content.encode("utf-8")
    
    chunks = process_uploaded_file(
        file_name=test_filename,
        file_bytes=test_bytes,
        chunk_size=150,
        chunk_overlap=20
    )
    
    assert len(chunks) > 0, "Should extract at least one chunk"
    for chunk in chunks:
        assert chunk.metadata["source"] == test_filename
        assert chunk.metadata["file_type"] == "txt"
        assert "chunk_index" in chunk.metadata
    logger.info(f"✅ Document split into {len(chunks)} chunks with correct metadata.")
    
    # 3. Test Vector DB Ingestion
    logger.info("Testing Vector Database indexing...")
    success = add_documents(chunks)
    assert success, "Ingestion to Chroma DB failed"
    
    doc_count = get_document_count()
    assert doc_count == len(chunks), f"Expected {len(chunks)} chunks, found {doc_count}"
    
    indexed_files = get_indexed_files()
    assert len(indexed_files) == 1, "Expected exactly 1 indexed file"
    assert indexed_files[0]["name"] == test_filename
    assert indexed_files[0]["chunk_count"] == len(chunks)
    logger.info("✅ Vector DB indexing verified. Files and chunks accounted for.")
    
    # 4. Test Similarity Search & Reranking
    logger.info("Testing Retrieval & Reranking...")
    query = "What is the goal of Project Antigravity?"
    retrieved = similarity_search(query, k=5)
    assert len(retrieved) > 0, "Retrieval returned 0 chunks"
    
    reranked = rerank_documents(query, retrieved, top_n=2)
    assert len(reranked) <= 2, "Reranked docs should be capped at top_n"
    assert "relevance_score" in reranked[0].metadata, "Reranked doc metadata should contain relevance_score"
    assert 0.0 <= reranked[0].metadata["relevance_score"] <= 1.0, "Relevance score should be normalized (0.0 to 1.0)"
    logger.info(f"✅ Retrieval and reranking succeeded. Top rerank score: {reranked[0].metadata['relevance_score']:.4f}")
    
    # 5. Test Conversational Generation (requires Groq key)
    logger.info("Testing RAG Generation...")
    if not settings.is_groq_configured():
        logger.warning("⚠️ GROQ_API_KEY not configured. Skipping LLM generation testing.")
    else:
        logger.info("Invoking ChatGroq RAG pipeline...")
        chat_history = []
        result = run_rag_chat(query, chat_history)
        
        assert "answer" in result, "Result must contain answer key"
        assert "sources" in result, "Result must contain sources key"
        assert len(result["sources"]) > 0, "Answer should be backed by retrieved sources"
        
        logger.info("Chat answer generated successfully:")
        logger.info(f"Answer: {result['answer']}")
        logger.info("✅ Conversational LLM RAG run verified.")
        
    clean_temp_dir()
    logger.info("=== All Verification Tests Passed Successfully! ===")

if __name__ == "__main__":
    test_pipeline()
