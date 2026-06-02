import os
import json
import time
import random
from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
from langsmith import Client
from langsmith.evaluation import evaluate, EvaluationResult
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

from src.config import settings
from src.logger import get_logger
from src.vector_store import get_vector_store, get_indexed_files, get_embeddings
from src.rag_chain import run_rag_chat, get_groq_llm
import numpy as np

logger = get_logger(__name__)

# Constants
DATASET_NAME = "advanced-rag-qa-dataset"

# ----------------------------------------------------
# LLM-as-a-Judge helper functions
# ----------------------------------------------------
def _run_groq_judge(system_prompt: str, user_prompt: str) -> Tuple[float, str]:
    """
    Invokes Groq to act as a judge, returning a tuple (score, reason).
    """
    try:
        # Use ChatGroq with a low temperature for grading consistency
        llm = get_groq_llm(temperature=0.0)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        # Request JSON output structure if supported or instruct strictly
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Clean any markdown block formatting
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        data = json.loads(content)
        score = float(data.get("score", 0.0))
        reason = data.get("reason", "Graded by Groq.")
        return score, reason
    except Exception as e:
        logger.error(f"Error invoking Groq judge: {e}")
        return 0.5, f"Grading failed: {e}"

# ----------------------------------------------------
# Ragas Framework Native Metrics Implementation
# ----------------------------------------------------
def grade_faithfulness(context: str, answer: str) -> Tuple[float, str]:
    """
    Computes Ragas-style Faithfulness:
    1. Extracts simple statements from the answer.
    2. Verifies whether each statement is supported by the context.
    3. Score = supported_statements / total_statements.
    """
    if not answer.strip() or not context.strip():
        return 0.0, "Empty answer or context."
        
    try:
        llm = get_groq_llm(temperature=0.0)
        
        # Step 1: Extract statements from answer
        extractor_prompt = (
            "You are an expert factual claim extractor. Given the following Answer, break it down "
            "into a list of simple, single-idea factual statements/claims.\n"
            "Output a single JSON object with the key 'statements' which is a list of strings.\n"
            "Do not write any commentary or markdown besides the raw JSON object."
        )
        user_prompt_ext = f"Answer:\n{answer}\n\nJSON Output:"
        
        msg_ext = [
            SystemMessage(content=extractor_prompt),
            HumanMessage(content=user_prompt_ext)
        ]
        res_ext = llm.invoke(msg_ext)
        content_ext = res_ext.content.strip()
        
        if content_ext.startswith("```json"):
            content_ext = content_ext[7:]
        if content_ext.endswith("```"):
            content_ext = content_ext[:-3]
        content_ext = content_ext.strip()
        
        data_ext = json.loads(content_ext)
        statements = data_ext.get("statements", [])
        
        if not statements:
            return 1.0, "No factual claims extracted from the answer."
            
        # Step 2: Verify each statement against the context
        verifier_prompt = (
            "You are an expert factual verifier. Given the following Context and a Statement, "
            "determine if the statement can be directly and fully inferred from the context.\n"
            "Output a single JSON object with the key 'verdict' which must be either 'Yes' "
            "(fully supported by the context) or 'No' (unsupported or partially unsupported).\n"
            "Do not write any commentary or markdown besides the raw JSON object."
        )
        
        supported_count = 0
        verification_details = []
        
        for stmt in statements:
            user_prompt_ver = f"Context:\n{context}\n\nStatement: {stmt}\n\nJSON Output:"
            msg_ver = [
                SystemMessage(content=verifier_prompt),
                HumanMessage(content=user_prompt_ver)
            ]
            res_ver = llm.invoke(msg_ver)
            content_ver = res_ver.content.strip()
            
            if content_ver.startswith("```json"):
                content_ver = content_ver[7:]
            if content_ver.endswith("```"):
                content_ver = content_ver[:-3]
            content_ver = content_ver.strip()
            
            data_ver = json.loads(content_ver)
            verdict = data_ver.get("verdict", "No")
            
            if verdict.lower() == "yes":
                supported_count += 1
                verification_details.append(f"🟢 [Yes] {stmt}")
            else:
                verification_details.append(f"🔴 [No] {stmt}")
                
        score = supported_count / len(statements)
        reason = f"Ragas Faithfulness Formula: {supported_count}/{len(statements)} supported claims.\n" + "\n".join(verification_details)
        return score, reason
    except Exception as e:
        logger.error(f"Error in Ragas Faithfulness evaluation: {e}")
        return 0.5, f"Ragas Faithfulness failed: {e}"

def grade_relevance(question: str, answer: str) -> Tuple[float, str]:
    """
    Computes Ragas-style Answer Relevance:
    1. Generates 3 hypothetical questions from the generated answer.
    2. Calculates the mean cosine similarity between the actual question and generated questions.
    """
    if not answer.strip() or not question.strip():
        return 0.0, "Empty question or answer."
        
    try:
        llm = get_groq_llm(temperature=0.0)
        
        # Step 1: Generate 3 hypothetical questions
        gen_prompt = (
            "You are a helpful assistant. Given the following Answer, generate 3 different hypothetical questions "
            "that this answer could directly and fully address.\n"
            "Output a single JSON object with the key 'questions' which is a list of 3 strings.\n"
            "Do not write any commentary or markdown besides the raw JSON object."
        )
        user_prompt_gen = f"Answer:\n{answer}\n\nJSON Output:"
        
        msg_gen = [
            SystemMessage(content=gen_prompt),
            HumanMessage(content=user_prompt_gen)
        ]
        res_gen = llm.invoke(msg_gen)
        content_gen = res_gen.content.strip()
        
        if content_gen.startswith("```json"):
            content_gen = content_gen[7:]
        if content_gen.endswith("```"):
            content_gen = content_gen[:-3]
        content_gen = content_gen.strip()
        
        data_gen = json.loads(content_gen)
        gen_questions = data_gen.get("questions", [])
        
        if not gen_questions:
            return 0.5, "Could not generate hypothetical questions."
            
        # Step 2: Embed the original question and the generated questions
        embeddings_model = get_embeddings()
        orig_emb = np.array(embeddings_model.embed_query(question))
        
        # Cosine similarity is the dot product (embeddings are already normalized)
        similarities = []
        details = []
        for q in gen_questions:
            q_emb = np.array(embeddings_model.embed_query(q))
            cos_sim = float(np.dot(orig_emb, q_emb))
            similarities.append(cos_sim)
            details.append(f"Hypothetical: '{q}' | Cosine Similarity: {cos_sim:.4f}")
            
        score = float(np.mean(similarities))
        score = max(0.0, min(1.0, score))
        
        reason = f"Ragas Answer Relevance (mean cosine similarity of 3 hypothetical queries):\n" + "\n".join(details)
        return score, reason
    except Exception as e:
        logger.error(f"Error in Ragas Answer Relevance: {e}")
        return 0.5, f"Ragas Answer Relevance failed: {e}"

def grade_correctness(ground_truth: str, answer: str) -> Tuple[float, str]:
    """
    Computes Ragas-style Answer Correctness:
    1. Computes semantic similarity (embeddings cosine similarity).
    2. Computes factual similarity (factual comparison judge).
    3. Score = 0.7 * semantic_similarity + 0.3 * factual_similarity.
    """
    if not answer.strip() or not ground_truth.strip():
        return 0.0, "Empty answer or ground truth."
        
    try:
        # 1. Semantic Similarity
        embeddings_model = get_embeddings()
        gt_emb = np.array(embeddings_model.embed_query(ground_truth))
        ans_emb = np.array(embeddings_model.embed_query(answer))
        semantic_sim = float(np.dot(gt_emb, ans_emb))
        semantic_sim = max(0.0, min(1.0, semantic_sim))
        
        # 2. Factual Similarity via LLM
        judge_prompt = (
            "You are an expert AI grader. Compare the student's Answer with the Ground Truth Answer.\n"
            "Rate the factual similarity/agreement between them on a scale of 0.0 to 1.0 (where 1.0 means all facts match, "
            "and 0.0 means completely different or contradictory facts).\n"
            "Output a single JSON object with the keys 'score' (float) and 'reason' (string).\n"
            "Do not write any commentary or markdown besides the raw JSON object."
        )
        user_prompt = f"Ground Truth:\n{ground_truth}\n\nStudent Answer:\n{answer}\n\nJSON Output:"
        factual_sim, reason_fact = _run_groq_judge(judge_prompt, user_prompt)
        
        # 3. Weighted score (Ragas weighting ratio: 70% semantic / 30% factual)
        score = 0.7 * semantic_sim + 0.3 * factual_sim
        score = max(0.0, min(1.0, score))
        
        reason = (
            f"Ragas Answer Correctness (0.7 * Semantic + 0.3 * Factual):\n"
            f"- Semantic Similarity: {semantic_sim:.4f}\n"
            f"- Factual Similarity: {factual_sim:.4f} (Reason: {reason_fact})"
        )
        return score, reason
    except Exception as e:
        logger.error(f"Error in Ragas Answer Correctness: {e}")
        return 0.5, f"Ragas Answer Correctness failed: {e}"

def grade_context_recall(ground_truth: str, context: str) -> Tuple[float, str]:
    """
    Computes Ragas-style Context Recall:
    1. Extracts statements from Ground Truth.
    2. Verifies whether each ground truth statement can be found in the retrieved context.
    3. Score = recalled_statements / total_statements.
    """
    if not ground_truth.strip() or not context.strip():
        return 0.0, "Empty ground truth or context."
        
    try:
        llm = get_groq_llm(temperature=0.0)
        
        # Step 1: Extract statements from Ground Truth
        extractor_prompt = (
            "You are an expert factual claim extractor. Given the following Ground Truth answer, break it down "
            "into a list of simple, single-idea factual statements/claims.\n"
            "Output a single JSON object with the key 'statements' which is a list of strings.\n"
            "Do not write any commentary or markdown besides the raw JSON object."
        )
        user_prompt_ext = f"Ground Truth:\n{ground_truth}\n\nJSON Output:"
        
        msg_ext = [
            SystemMessage(content=extractor_prompt),
            HumanMessage(content=user_prompt_ext)
        ]
        res_ext = llm.invoke(msg_ext)
        content_ext = res_ext.content.strip()
        
        if content_ext.startswith("```json"):
            content_ext = content_ext[7:]
        if content_ext.endswith("```"):
            content_ext = content_ext[:-3]
        content_ext = content_ext.strip()
        
        data_ext = json.loads(content_ext)
        gt_statements = data_ext.get("statements", [])
        
        if not gt_statements:
            return 1.0, "No statements extracted from the ground truth."
            
        # Step 2: Verify each gt_statement against retrieved context
        verifier_prompt = (
            "You are an expert factual verifier. Given the following Context and a Statement, "
            "determine if the statement can be directly and fully inferred from the context.\n"
            "Output a single JSON object with the key 'verdict' which must be either 'Yes' "
            "(fully supported by the context) or 'No' (unsupported or partially unsupported).\n"
            "Do not write any commentary or markdown besides the raw JSON object."
        )
        
        present_count = 0
        details = []
        
        for stmt in gt_statements:
            user_prompt_ver = f"Context:\n{context}\n\nStatement: {stmt}\n\nJSON Output:"
            msg_ver = [
                SystemMessage(content=verifier_prompt),
                HumanMessage(content=user_prompt_ver)
            ]
            res_ver = llm.invoke(msg_ver)
            content_ver = res_ver.content.strip()
            
            if content_ver.startswith("```json"):
                content_ver = content_ver[7:]
            if content_ver.endswith("```"):
                content_ver = content_ver[:-3]
            content_ver = content_ver.strip()
            
            data_ver = json.loads(content_ver)
            verdict = data_ver.get("verdict", "No")
            
            if verdict.lower() == "yes":
                present_count += 1
                details.append(f"🟢 [Recalled] {stmt}")
            else:
                details.append(f"🔴 [Missed] {stmt}")
                
        score = present_count / len(gt_statements)
        reason = f"Ragas Context Recall Formula: {present_count}/{len(gt_statements)} ground truth claims present in context.\n" + "\n".join(details)
        return score, reason
    except Exception as e:
        logger.error(f"Error in Ragas Context Recall: {e}")
        return 0.5, f"Ragas Context Recall failed: {e}"

# ----------------------------------------------------
# Native LangSmith Evaluator Callbacks
# ----------------------------------------------------
def hit_rate_evaluator(run, example) -> EvaluationResult:
    gt_source = example.outputs.get("source")
    retrieved_sources = [s.get("source") for s in run.outputs.get("sources", [])]
    
    score = 0.0
    if gt_source and retrieved_sources:
        # Check if the exact filename is matched in retrieved sources
        if any(gt_source.lower() in src.lower() for src in retrieved_sources):
            score = 1.0
            
    return EvaluationResult(key="hit_rate", score=score)

def mrr_evaluator(run, example) -> EvaluationResult:
    gt_source = example.outputs.get("source")
    retrieved_sources = [s.get("source") for s in run.outputs.get("sources", [])]
    
    score = 0.0
    if gt_source and retrieved_sources:
        for idx, src in enumerate(retrieved_sources):
            if gt_source.lower() in src.lower():
                score = 1.0 / (idx + 1)
                break
                
    return EvaluationResult(key="mrr", score=score)

def faithfulness_eval_wrapper(run, example) -> EvaluationResult:
    answer = run.outputs.get("answer", "")
    sources = run.outputs.get("sources", [])
    context = "\n\n".join([s.get("content", "") for s in sources])
    
    score, reason = grade_faithfulness(context, answer)
    return EvaluationResult(key="faithfulness", score=score, comment=reason)

def relevance_eval_wrapper(run, example) -> EvaluationResult:
    question = run.inputs.get("query", "")
    answer = run.outputs.get("answer", "")
    
    score, reason = grade_relevance(question, answer)
    return EvaluationResult(key="relevance", score=score, comment=reason)

def correctness_eval_wrapper(run, example) -> EvaluationResult:
    ground_truth = example.outputs.get("ground_truth", "")
    answer = run.outputs.get("answer", "")
    
    score, reason = grade_correctness(ground_truth, answer)
    return EvaluationResult(key="correctness", score=score, comment=reason)

def context_recall_eval_wrapper(run, example) -> EvaluationResult:
    ground_truth = example.outputs.get("ground_truth", "")
    sources = run.outputs.get("sources", [])
    context = "\n\n".join([s.get("content", "") for s in sources])
    
    score, reason = grade_context_recall(ground_truth, context)
    return EvaluationResult(key="context_recall", score=score, comment=reason)

# ----------------------------------------------------
# QA Dataset Generator
# ----------------------------------------------------
def generate_synthetic_qa_pairs(num_questions: int = 5) -> List[Dict[str, Any]]:
    """
    Selects random document chunks from ChromaDB and uses Groq to generate
    QA test cases: Question, Ground Truth Answer, and Source Document name.
    """
    logger.info(f"Generating {num_questions} synthetic QA pairs from indexed documents...")
    try:
        vector_store = get_vector_store()
        data = vector_store.get()
        documents = data.get("documents", [])
        metadatas = data.get("metadatas", [])
        
        if not documents:
            logger.warning("No documents indexed. Cannot generate QA pairs.")
            return []
            
        # Select random chunks
        indices = list(range(len(documents)))
        random.shuffle(indices)
        selected_indices = indices[:min(num_questions * 2, len(indices))]  # pull a few extra in case of failures
        
        qa_pairs = []
        llm = get_groq_llm(temperature=0.3)
        
        sys_prompt = (
            "You are an expert test creator. Given a text chunk from a document, generate a high-quality "
            "question and its corresponding factual answer based ONLY on the text. The answer must be "
            "fully deducible from the provided text.\n"
            "Output a single JSON object with the keys:\n"
            '- "question": string (a clear, professional query based on the text)\n'
            '- "ground_truth": string (a detailed, factual answer based strictly on the text)\n'
            "Do not write anything else besides the raw JSON object."
        )
        
        for idx in selected_indices:
            if len(qa_pairs) >= num_questions:
                break
                
            text = documents[idx]
            meta = metadatas[idx]
            source = meta.get("source", "Unknown Document")
            
            user_prompt = f"Document Source: {source}\nText Chunk:\n{text}\n\nJSON Output:"
            
            try:
                messages = [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=user_prompt)
                ]
                response = llm.invoke(messages)
                content = response.content.strip()
                
                # Clean Markdown
                if content.startswith("```json"):
                    content = content[7:]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()
                
                data_json = json.loads(content)
                
                qa_pairs.append({
                    "question": data_json["question"],
                    "ground_truth": data_json["ground_truth"],
                    "source": source,
                    "chunk_text": text
                })
                logger.info(f"Generated QA pair for source '{source}'")
            except Exception as ex:
                logger.warning(f"Failed to generate QA pair for index {idx}: {ex}")
                continue
                
        return qa_pairs
    except Exception as e:
        logger.error(f"Error generating QA pairs: {e}")
        return []

# ----------------------------------------------------
# Dataset Upload and Sync
# ----------------------------------------------------
def sync_evaluation_dataset(qa_pairs: List[Dict[str, Any]]) -> bool:
    """
    Creates or updates the QA dataset on LangSmith.
    """
    if not settings.is_langchain_configured():
        logger.warning("LangChain API key not configured. Skipping dataset upload.")
        return False
        
    try:
        client = Client(api_url="https://api.smith.langchain.com", api_key=settings.langchain_api_key)
        
        # Check if dataset exists
        datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
        dataset = None
        if datasets:
            dataset = datasets[0]
            logger.info(f"Found existing LangSmith dataset: {DATASET_NAME}. Updating instances...")
        else:
            dataset = client.create_dataset(
                dataset_name=DATASET_NAME, 
                description="Synthetic evaluation dataset for Advanced RAG Chatbot"
            )
            logger.info(f"Created new LangSmith dataset: {DATASET_NAME}")
            
        # Add new examples
        for pair in qa_pairs:
            # Check if this exact question is already in the dataset to avoid duplicates
            existing = list(client.list_examples(dataset_id=dataset.id, query=pair["question"]))
            if not existing:
                client.create_example(
                    inputs={"query": pair["question"]},
                    outputs={"ground_truth": pair["ground_truth"], "source": pair["source"]},
                    dataset_id=dataset.id
                )
        logger.info("LangSmith dataset synced successfully.")
        return True
    except Exception as e:
        logger.error(f"Error syncing dataset with LangSmith: {e}")
        return False

# ----------------------------------------------------
# Execution Pipeline
# ----------------------------------------------------
def save_local_eval_run(summary: Dict[str, Any], run_count: int):
    """
    Saves a summary of an evaluation run to a local JSON file.
    """
    history_file = os.path.join("logs", "local_eval_history.json")
    os.makedirs("logs", exist_ok=True)
    
    history = []
    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception as e:
            logger.error(f"Error loading local evaluation history: {e}")
            history = []
            
    # Add new run
    run_date = time.strftime("%Y-%m-%d %H:%M")
    run_entry = {
        "Date": run_date,
        "Project": summary.get("project_name", "local-eval-run"),
        "Hit Rate": summary["hit_rate"],
        "MRR": summary["mrr"],
        "Faithfulness": summary["faithfulness"],
        "Relevance": summary["relevance"],
        "Correctness": summary["correctness"],
        "Context Recall": summary["context_recall"],
        "Runs": run_count,
        "Url": summary.get("project_url", "Local Run")
    }
    history.append(run_entry)
    
    try:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        logger.info(f"Saved eval run to local history file: {history_file}")
    except Exception as e:
        logger.error(f"Error writing local evaluation history: {e}")

def run_local_evaluation(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluates QA pairs locally using native LLM-as-a-judge scoring functions.
    """
    logger.info(f"Running local evaluation suite on {len(qa_pairs)} test cases...")
    results = []
    
    for idx, pair in enumerate(qa_pairs):
        logger.info(f"Evaluating local query {idx+1}/{len(qa_pairs)}: '{pair['question']}'")
        try:
            # Run RAG chat (this will be traced to LangSmith if tracing is on)
            res = run_rag_chat(query=pair["question"], chat_history=[])
            answer = res["answer"]
            sources = res["sources"]
            context = "\n\n".join([s.get("content", "") for s in sources])
            
            retrieved_sources = [s.get("source", "") for s in sources]
            gt_source = pair["source"]
            
            # Hit Rate
            hit = 0.0
            if gt_source and retrieved_sources:
                if any(gt_source.lower() in src.lower() for src in retrieved_sources):
                    hit = 1.0
            
            # MRR
            mrr = 0.0
            if gt_source and retrieved_sources:
                for rank_idx, src in enumerate(retrieved_sources):
                    if gt_source.lower() in src.lower():
                        mrr = 1.0 / (rank_idx + 1)
                        break
            
            # Faithfulness
            faithfulness, _ = grade_faithfulness(context, answer)
            
            # Relevance
            relevance, _ = grade_relevance(pair["question"], answer)
            
            # Correctness
            correctness, _ = grade_correctness(pair["ground_truth"], answer)
            
            # Context Recall
            context_recall, _ = grade_context_recall(pair["ground_truth"], context)
            
            results.append({
                "hit_rate": hit,
                "mrr": mrr,
                "faithfulness": faithfulness,
                "relevance": relevance,
                "correctness": correctness,
                "context_recall": context_recall
            })
        except Exception as e:
            logger.error(f"Error in local evaluation for test case {idx+1}: {e}")
            
    if not results:
        return {"error": "Local evaluation failed to process any test cases."}
        
    summary = {
        "hit_rate": float(np.mean([r["hit_rate"] for r in results])),
        "mrr": float(np.mean([r["mrr"] for r in results])),
        "faithfulness": float(np.mean([r["faithfulness"] for r in results])),
        "relevance": float(np.mean([r["relevance"] for r in results])),
        "correctness": float(np.mean([r["correctness"] for r in results])),
        "context_recall": float(np.mean([r["context_recall"] for r in results])),
        "project_name": f"local-eval-{int(time.time())}",
        "project_url": "Local Run"
    }
    
    save_local_eval_run(summary, len(results))
    return summary

# ----------------------------------------------------
# Execution Pipeline
# ----------------------------------------------------
def run_evaluation_suite(num_test_cases: int = 5) -> Dict[str, Any]:
    """
    Full pipeline to run evaluations:
    1. Generates synthetic test cases from Chroma DB.
    2. Tries to run evaluations via LangSmith (syncing dataset and executing evaluate).
    3. If LangSmith fails or is forbidden, falls back to running evaluations locally.
    4. Saves results to local history and returns the summary.
    """
    # Always generate synthetic QA pairs first
    qa_pairs = generate_synthetic_qa_pairs(num_questions=num_test_cases)
    if not qa_pairs:
        return {"error": "No documents indexed. Please index documents in the Document Hub first."}
        
    # Check if LangSmith is configured and try to run it
    if settings.is_langchain_configured():
        logger.info("Attempting LangSmith evaluation run...")
        try:
            client = Client(api_url="https://api.smith.langchain.com", api_key=settings.langchain_api_key)
            
            # Sync dataset
            datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
            dataset = None
            if datasets:
                dataset = datasets[0]
                logger.info(f"Found existing LangSmith dataset: {DATASET_NAME}.")
            else:
                dataset = client.create_dataset(
                    dataset_name=DATASET_NAME, 
                    description="Synthetic evaluation dataset for Advanced RAG Chatbot"
                )
                logger.info(f"Created new LangSmith dataset: {DATASET_NAME}")
                
            # Add examples
            for pair in qa_pairs:
                existing = list(client.list_examples(dataset_id=dataset.id, query=pair["question"]))
                if not existing:
                    client.create_example(
                        inputs={"query": pair["question"]},
                        outputs={"ground_truth": pair["ground_truth"], "source": pair["source"]},
                        dataset_id=dataset.id
                    )
            
            # Define target function
            def target(inputs: dict) -> dict:
                res = run_rag_chat(query=inputs["query"], chat_history=[])
                return {
                    "answer": res["answer"],
                    "sources": res["sources"]
                }

            logger.info("Running LangSmith evaluate function...")
            experiment_results = evaluate(
                target,
                data=DATASET_NAME,
                evaluators=[
                    hit_rate_evaluator,
                    mrr_evaluator,
                    faithfulness_eval_wrapper,
                    relevance_eval_wrapper,
                    correctness_eval_wrapper,
                    context_recall_eval_wrapper
                ],
                experiment_prefix="rag-eval-run"
            )
            
            # Retrieve experiment statistics
            project_id = experiment_results.experiment_id
            project_name = experiment_results.experiment_name
            project_url = experiment_results.url
            
            logger.info(f"LangSmith evaluation project created: {project_name}")
            
            # Fetch project details with stats
            project_stats = client.read_project(project_id=project_id, include_stats=True)
            feedback_stats = project_stats.feedback_stats or {}
            
            summary_metrics = {
                "hit_rate": feedback_stats.get("hit_rate", {}).get("mean", 0.0),
                "mrr": feedback_stats.get("mrr", {}).get("mean", 0.0),
                "faithfulness": feedback_stats.get("faithfulness", {}).get("mean", 0.0),
                "relevance": feedback_stats.get("relevance", {}).get("mean", 0.0),
                "correctness": feedback_stats.get("correctness", {}).get("mean", 0.0),
                "context_recall": feedback_stats.get("context_recall", {}).get("mean", 0.0),
                "project_name": project_name,
                "project_url": project_url
            }
            
            # Save this run to local history
            save_local_eval_run(summary_metrics, len(qa_pairs))
            return summary_metrics
            
        except Exception as ex:
            logger.warning(f"LangSmith evaluation pipeline failed: {ex}. Falling back to local execution.")
            
    # Fallback to local evaluation
    return run_local_evaluation(qa_pairs)

# ----------------------------------------------------
# Fetch Dashboard statistics
# ----------------------------------------------------
def fetch_evaluation_dashboard_data() -> pd.DataFrame:
    """
    Queries LangSmith and local history for evaluation runs
    and compiles average metrics per run for rendering.
    """
    # 1. Read local history
    history_file = os.path.join("logs", "local_eval_history.json")
    local_data = []
    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                local_data = json.load(f)
        except Exception as e:
            logger.error(f"Error loading local evaluation history: {e}")
            
    # 2. Try fetching from LangSmith
    langsmith_data = []
    if settings.is_langchain_configured():
        try:
            client = Client(api_url="https://api.smith.langchain.com", api_key=settings.langchain_api_key)
            projects = list(client.list_projects(include_stats=True))
            
            # Filter projects that run on a dataset and match our evaluation name prefix
            eval_projects = [
                p for p in projects 
                if p.reference_dataset_id is not None and p.name.startswith("rag-eval-run")
            ]
            
            # Sort by start time ascending
            eval_projects = sorted(eval_projects, key=lambda x: x.start_time or 0)
            
            for p in eval_projects:
                stats = getattr(p, "feedback_stats", None) or {}
                if not stats:
                    try:
                        p_detail = client.read_project(project_id=p.id, include_stats=True)
                        stats = p_detail.feedback_stats or {}
                    except Exception:
                        stats = {}
                
                start_date = "Unknown"
                if p.start_time:
                    start_date = p.start_time.strftime("%Y-%m-%d %H:%M")
                    
                langsmith_data.append({
                    "Date": start_date,
                    "Project": p.name,
                    "Hit Rate": stats.get("hit_rate", {}).get("mean", 0.0),
                    "MRR": stats.get("mrr", {}).get("mean", 0.0),
                    "Faithfulness": stats.get("faithfulness", {}).get("mean", 0.0),
                    "Relevance": stats.get("relevance", {}).get("mean", 0.0),
                    "Correctness": stats.get("correctness", {}).get("mean", 0.0),
                    "Context Recall": stats.get("context_recall", {}).get("mean", 0.0),
                    "Runs": p.run_count or 0,
                    "Url": f"https://smith.langchain.com/o/default/projects/p/{p.id}?tab=eval"
                })
        except Exception as e:
            logger.warning(f"Could not fetch historical runs from LangSmith (falling back to local history): {e}")
            
    # Deduplicate local vs LangSmith runs using Project name
    seen_projects = set()
    combined_data = []
    
    for run in langsmith_data:
        combined_data.append(run)
        seen_projects.add(run["Project"])
        
    for run in local_data:
        if run["Project"] not in seen_projects:
            combined_data.append(run)
            seen_projects.add(run["Project"])
            
    if not combined_data:
        return pd.DataFrame()
        
    df = pd.DataFrame(combined_data)
    df = df.sort_values(by="Date", ascending=True)
    return df
