import numpy as np
from typing import List, Optional
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from src.config import settings
from src.logger import get_logger

logger = get_logger(__name__)

# Global cache for the CrossEncoder model
_rerank_model: Optional[CrossEncoder] = None

def get_rerank_model() -> CrossEncoder:
    """
    Initializes and caches the CrossEncoder reranker model.
    """
    global _rerank_model
    if _rerank_model is None:
        logger.info(f"Loading CrossEncoder model: {settings.rerank_model_name}...")
        try:
            _rerank_model = CrossEncoder(
                settings.rerank_model_name,
                device="cpu" # Force CPU for local runtime stability
            )
            logger.info("CrossEncoder model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load CrossEncoder model: {e}")
            raise e
    return _rerank_model

def rerank_documents(query: str, documents: List[Document], top_n: int = 5) -> List[Document]:
    """
    Reranks document chunks based on semantic compatibility with the query using a CrossEncoder.
    Appends a relevance_score (0.0 to 1.0) to each document's metadata.
    
    Args:
        query: The user query string.
        documents: List of retrieved candidate documents.
        top_n: Number of documents to return after reranking.
        
    Returns:
        List[Document]: Reranked documents sorted by relevance score, capped at top_n.
    """
    if not documents:
        return []
        
    try:
        model = get_rerank_model()
        logger.info(f"Reranking {len(documents)} candidate chunks for query: '{query}'")
        
        # Prepare pairs: [query, text]
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Get relevance scores (raw logits)
        raw_scores = model.predict(pairs)
        
        # Apply sigmoid to normalize logit scores to a 0.0 - 1.0 range
        for doc, raw_score in zip(documents, raw_scores):
            # Sigmoid conversion
            normalized_score = 1.0 / (1.0 + np.exp(-raw_score))
            doc.metadata["relevance_score"] = float(normalized_score)
            
        # Sort by relevance_score in descending order
        reranked = sorted(
            documents, 
            key=lambda x: x.metadata.get("relevance_score", 0.0), 
            reverse=True
        )
        
        # Log top score details
        if reranked:
            logger.info(f"Reranking finished. Top score: {reranked[0].metadata['relevance_score']:.4f}")
            
        return reranked[:top_n]
    except Exception as e:
        logger.error(f"Error during document reranking: {e}")
        # In case of failure, fall back to returning the original documents without scores
        for doc in documents:
            doc.metadata["relevance_score"] = 0.5  # default neutral score
        return documents[:top_n]
