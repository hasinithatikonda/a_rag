import os
from typing import List, Dict, Any, Tuple
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from src.config import settings
from src.logger import get_logger
from src.vector_store import similarity_search
from src.reranker import rerank_documents

logger = get_logger(__name__)

# Apply global LangChain/LangSmith environment configurations
settings.setup_langchain_env()

def get_groq_llm(temperature: float = 0.0) -> ChatGroq:
    """
    Returns an initialized ChatGroq LLM instance.
    """
    if not settings.is_groq_configured():
        raise ValueError("GROQ_API_KEY is not set or is invalid. Please check your .env file.")
        
    return ChatGroq(
        groq_api_key=settings.groq_api_key,
        model_name=settings.groq_model_name,
        temperature=temperature,
        max_tokens=None,
        timeout=30,
        max_retries=2
    )

def reformulate_query(query: str, chat_history: List[Tuple[str, str]]) -> str:
    """
    Given chat history and the current user query, reformulate it into a standalone question.
    """
    if not chat_history:
        return query
        
    try:
        llm = get_groq_llm(temperature=0.0)
        
        # Format chat history into text
        history_str = ""
        for role, text in chat_history:
            history_str += f"{role.upper()}: {text}\n"
            
        system_prompt = (
            "Given a chat history and the latest user question which might reference context "
            "in the chat history, formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, just reformulate it "
            "if needed and otherwise return it as is."
        )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Chat History:\n{history_str}\nLatest Question: {query}\nStandalone Question:")
        ]
        
        response = llm.invoke(messages)
        standalone_query = response.content.strip()
        logger.info(f"Reformulated query from '{query}' to '{standalone_query}'")
        return standalone_query
    except Exception as e:
        logger.error(f"Error during query reformulation: {e}")
        return query

@traceable(run_type="chain", name="RAG Chatbot Pipeline")
def run_rag_chat(
    query: str, 
    chat_history: List[Tuple[str, str]] = None,
    top_k_retrieval: int = 15,
    top_n_rerank: int = 4
) -> Dict[str, Any]:
    """
    Runs the advanced conversational RAG pipeline:
    1. Reformulates the question if history exists.
    2. Performs similarity search in ChromaDB.
    3. Reranks the retrieved documents locally.
    4. Generates a citation-aware response using ChatGroq.
    5. Returns response, sources, scores, and the LangSmith run ID.
    """
    if chat_history is None:
        chat_history = []
        
    run_tree = get_current_run_tree()
    run_id = str(run_tree.id) if run_tree else None
    
    # 1. Reformulate question if chat history exists
    standalone_query = reformulate_query(query, chat_history)
    
    # 2. Retrieve documents
    retrieved_docs = similarity_search(standalone_query, k=top_k_retrieval)
    
    if not retrieved_docs:
        # Fallback if DB is empty
        try:
            llm = get_groq_llm(temperature=0.7)
            sys_msg = (
                "You are an advanced domain-specific assistant. Currently, there are no documents "
                "loaded in the knowledge base. Inform the user politely that no document database exists yet, "
                "but offer to answer their query based on your general knowledge if they'd like, or prompt them "
                "to upload documents."
            )
            messages = [SystemMessage(content=sys_msg)]
            for role, text in chat_history:
                if role.lower() == "user":
                    messages.append(HumanMessage(content=text))
                else:
                    messages.append(AIMessage(content=text))
            messages.append(HumanMessage(content=query))
            response = llm.invoke(messages)
            return {
                "answer": response.content,
                "sources": [],
                "standalone_query": standalone_query,
                "run_id": run_id
            }
        except Exception as e:
            return {
                "answer": f"Error: Unable to generate response. (Vector database is empty and LLM invocation failed: {e})",
                "sources": [],
                "standalone_query": standalone_query,
                "run_id": run_id
            }

    # 3. Rerank documents
    reranked_docs = rerank_documents(standalone_query, retrieved_docs, top_n=top_n_rerank)
    
    # 4. Generate context-aware response
    context_str = ""
    for idx, doc in enumerate(reranked_docs):
        src_name = doc.metadata.get("source", "Unknown Document")
        context_str += f"--- DOCUMENT {idx+1} [Source: {src_name}] ---\n"
        context_str += f"{doc.page_content}\n\n"
        
    system_prompt = (
        "You are an advanced, domain-specific AI assistant specializing in the GATE Exam. "
        "Answer the user's question using ONLY the provided context. If the context does not contain "
        "enough information to answer the question, state that you do not know. Do not make up answers.\n\n"
        "Citations Rules:\n"
        "1. For each fact or claim, cite your sources directly inside the text using brackets, "
        "specifying the document source exactly, for example [Source: DocumentName.pdf] or [DocumentName.pdf].\n"
        "2. Do not generalize sources; be specific to the context documents provided.\n"
        "3. Provide a clear, natural flow, while maintaining strict adherence to the facts in the context.\n\n"
        "Relevance Filtering:\n"
        "If the user's question is completely irrelevant to the GATE Exam, engineering subjects (such as computer science, "
        "electronics, electrical, mechanical, civil, mathematics), general aptitude, or exam preparation, you MUST "
        "politely decline to answer. Reply with a grammatically correct message instructing the user to ask a "
        "question on a relevant GATE exam topic (e.g., 'I am sorry, but I am configured to assist only with GATE exam-related topics. "
        "Please ask a question regarding a relevant subject such as computer science, engineering mathematics, general aptitude, or study strategies.')."
    )
    
    messages = [
        SystemMessage(content=system_prompt),
    ]
    
    # Append chat history
    for role, text in chat_history:
        if role.lower() == "user":
            messages.append(HumanMessage(content=text))
        else:
            messages.append(AIMessage(content=text))
            
    # Prompt with current query and context
    user_prompt = (
        f"Context Documents:\n{context_str}\n"
        f"Question: {standalone_query}\n\n"
        f"Answer:"
    )
    messages.append(HumanMessage(content=user_prompt))
    
    try:
        llm = get_groq_llm(temperature=0.0) # Low temperature for high factual recall
        logger.info(f"Invoking ChatGroq ({settings.groq_model_name}) for response...")
        response = llm.invoke(messages)
        answer = response.content
        
        # Prepare sources return list
        sources_list = []
        for doc in reranked_docs:
            sources_list.append({
                "source": doc.metadata.get("source", "Unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "relevance_score": doc.metadata.get("relevance_score", 0.5),
                "content": doc.page_content,
                "page": doc.metadata.get("page", None)
            })
            
        logger.info("Response generated successfully.")
        return {
            "answer": answer,
            "sources": sources_list,
            "standalone_query": standalone_query,
            "run_id": run_id
        }
    except Exception as e:
        logger.error(f"Error generating answer from ChatGroq: {e}")
        return {
            "answer": f"Error generating answer: {e}",
            "sources": [],
            "standalone_query": standalone_query,
            "run_id": run_id
        }
