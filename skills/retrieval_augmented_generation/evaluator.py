"""
Evaluation framework for RAG systems.

This module provides comprehensive evaluation capabilities for RAG systems
including retrieval metrics (precision, recall, F1, MRR) and end-to-end accuracy.
"""

import logging
import numpy as np
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Set, Callable, Tuple, Optional
import anthropic
import os

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Comprehensive evaluation framework for RAG systems.
    """
    
    def __init__(self, api_key: Optional[str] = None, eval_model: str = "claude-3-5-sonnet-20241022"):
        """
        Initialize RAG evaluator.
        
        Args:
            api_key: Anthropic API key for LLM-based evaluation.
            eval_model: Model to use for end-to-end evaluation.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if self.api_key:
            self.client = anthropic.Anthropic(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("No API key provided. End-to-end evaluation will be disabled.")
        
        self.eval_model = eval_model
    
    def calculate_mrr(self, retrieved_links: List[str], correct_links: Set[str]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR).
        
        Args:
            retrieved_links: List of retrieved document links/IDs.
            correct_links: Set of correct document links/IDs.
            
        Returns:
            MRR score (0-1).
        """
        for i, link in enumerate(retrieved_links, 1):
            if link in correct_links:
                return 1 / i
        return 0
    
    def evaluate_retrieval_single(self, retrieved_links: List[str], 
                                correct_links: List[str]) -> Dict[str, float]:
        """
        Evaluate retrieval for a single query.
        
        Args:
            retrieved_links: List of retrieved document links/IDs.
            correct_links: List of correct document links/IDs.
            
        Returns:
            Dictionary with precision, recall, F1, and MRR scores.
        """
        correct_set = set(correct_links)
        retrieved_set = set(retrieved_links)
        
        true_positives = len(retrieved_set & correct_set)
        
        precision = true_positives / len(retrieved_links) if retrieved_links else 0
        recall = true_positives / len(correct_links) if correct_links else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        mrr = self.calculate_mrr(retrieved_links, correct_set)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'mrr': mrr
        }
    
    def evaluate_retrieval(self, retrieval_function: Callable, 
                         evaluation_data: List[Dict[str, Any]],
                         rag_system: Any) -> Dict[str, Any]:
        """
        Evaluate retrieval performance across multiple queries.
        
        Args:
            retrieval_function: Function that takes (query, system) and returns (docs, context).
            evaluation_data: List of evaluation samples with 'question' and 'correct_chunks'.
            rag_system: RAG system to evaluate.
            
        Returns:
            Dictionary with aggregated retrieval metrics.
        """
        all_metrics = []
        detailed_results = []
        
        for i, item in enumerate(evaluation_data):
            try:
                # Get retrieval results
                retrieved_docs, _ = retrieval_function(item['question'], rag_system)
                
                # Extract links/IDs from retrieved documents
                retrieved_links = []
                for doc in retrieved_docs:
                    metadata = doc.get('metadata', {})
                    link = metadata.get('chunk_link', metadata.get('url', metadata.get('id', '')))
                    if link:
                        retrieved_links.append(link)
                
                # Calculate metrics
                metrics = self.evaluate_retrieval_single(retrieved_links, item['correct_chunks'])
                all_metrics.append(metrics)
                
                detailed_results.append({
                    'question': item['question'],
                    'retrieved_links': retrieved_links,
                    'correct_links': item['correct_chunks'],
                    **metrics
                })
                
                if (i + 1) % 10 == 0:
                    avg_f1 = np.mean([m['f1'] for m in all_metrics])
                    logger.info(f"Processed {i + 1}/{len(evaluation_data)} items. Current Avg F1: {avg_f1:.4f}")
                
            except Exception as e:
                logger.error(f"Error evaluating item {i}: {e}")
                # Add zero metrics for failed evaluations
                zero_metrics = {'precision': 0, 'recall': 0, 'f1': 0, 'mrr': 0}
                all_metrics.append(zero_metrics)
                detailed_results.append({
                    'question': item['question'],
                    'retrieved_links': [],
                    'correct_links': item['correct_chunks'],
                    'error': str(e),
                    **zero_metrics
                })
        
        # Calculate aggregate metrics
        if all_metrics:
            aggregate = {
                'avg_precision': np.mean([m['precision'] for m in all_metrics]),
                'avg_recall': np.mean([m['recall'] for m in all_metrics]),
                'avg_f1': np.mean([m['f1'] for m in all_metrics]),
                'avg_mrr': np.mean([m['mrr'] for m in all_metrics]),
                'num_queries': len(all_metrics)
            }
        else:
            aggregate = {
                'avg_precision': 0, 'avg_recall': 0, 'avg_f1': 0, 'avg_mrr': 0, 'num_queries': 0
            }
        
        return {
            'aggregate': aggregate,
            'detailed': detailed_results
        }
    
    def evaluate_end_to_end_single(self, query: str, generated_answer: str, 
                                  correct_answer: str) -> Dict[str, Any]:
        """
        Evaluate a single end-to-end result using LLM-as-judge.
        
        Args:
            query: Original question.
            generated_answer: Generated answer from RAG system.
            correct_answer: Reference correct answer.
            
        Returns:
            Dictionary with evaluation result.
        """
        if not self.client:
            return {
                'is_correct': False,
                'explanation': 'No evaluator client available',
                'error': 'Missing API key'
            }
        
        prompt = f"""
        You are an AI assistant tasked with evaluating the correctness of answers to questions.
        
        Question: {query}
        
        Correct Answer: {correct_answer}
        
        Generated Answer: {generated_answer}
        
        Is the Generated Answer correct based on the Correct Answer? You should pay attention to the substance of the answer, and ignore minute details that may differ.
        
        Small differences or changes in wording don't matter. If the generated answer and correct answer are saying essentially the same thing then that generated answer should be marked correct.
        
        However, if there is any critical piece of information which is missing from the generated answer in comparison to the correct answer, then we should mark this as incorrect.
        
        Finally, if there are any direct contradictions between the correct answer and generated answer, we should deem the generated answer to be incorrect.
        
        Respond in the following XML format:
        <evaluation>
        <content>
        <explanation>Your explanation here</explanation>
        <is_correct>true/false</is_correct>
        </content>
        </evaluation>
        """
        
        try:
            response = self.client.messages.create(
                model=self.eval_model,
                max_tokens=1500,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<evaluation>"}
                ],
                temperature=0,
                stop_sequences=["</evaluation>"]
            )
            
            response_text = response.content[0].text
            evaluation = ET.fromstring(response_text)
            
            explanation = evaluation.find('.//explanation').text
            is_correct = evaluation.find('.//is_correct').text.lower() == 'true'
            
            return {
                'is_correct': is_correct,
                'explanation': explanation
            }
            
        except ET.ParseError as e:
            logger.error(f"XML parsing error: {e}")
            # Fallback: simple string matching
            is_correct = 'true' in response.content[0].text.lower()
            return {
                'is_correct': is_correct,
                'explanation': f'XML parsing failed, used fallback. Response: {response.content[0].text[:200]}',
                'error': str(e)
            }
        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            return {
                'is_correct': False,
                'explanation': f'Evaluation failed: {str(e)}',
                'error': str(e)
            }
    
    def evaluate_end_to_end(self, answer_function: Callable,
                          evaluation_data: List[Dict[str, Any]],
                          rag_system: Any) -> Dict[str, Any]:
        """
        Evaluate end-to-end performance across multiple queries.
        
        Args:
            answer_function: Function that takes (query, system) and returns answer.
            evaluation_data: List of evaluation samples with 'question' and 'correct_answer'.
            rag_system: RAG system to evaluate.
            
        Returns:
            Dictionary with end-to-end evaluation results.
        """
        results = []
        correct_count = 0
        
        for i, item in enumerate(evaluation_data):
            try:
                # Generate answer
                generated_answer = answer_function(item['question'], rag_system)
                
                # Evaluate answer
                eval_result = self.evaluate_end_to_end_single(
                    item['question'], 
                    generated_answer, 
                    item['correct_answer']
                )
                
                if eval_result['is_correct']:
                    correct_count += 1
                
                results.append({
                    'question': item['question'],
                    'generated_answer': generated_answer,
                    'correct_answer': item['correct_answer'],
                    **eval_result
                })
                
                if (i + 1) % 10 == 0:
                    current_accuracy = correct_count / (i + 1)
                    logger.info(f"Processed {i + 1}/{len(evaluation_data)} questions. Current Accuracy: {current_accuracy:.4f}")
                
            except Exception as e:
                logger.error(f"Error evaluating question {i}: {e}")
                results.append({
                    'question': item['question'],
                    'generated_answer': '',
                    'correct_answer': item['correct_answer'],
                    'is_correct': False,
                    'explanation': f'Error: {str(e)}',
                    'error': str(e)
                })
        
        accuracy = correct_count / len(evaluation_data) if evaluation_data else 0
        
        return {
            'accuracy': accuracy,
            'correct_count': correct_count,
            'total_count': len(evaluation_data),
            'detailed': results
        }
    
    def comprehensive_evaluation(self, rag_system: Any, 
                               evaluation_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run comprehensive evaluation including both retrieval and end-to-end metrics.
        
        Args:
            rag_system: RAG system to evaluate.
            evaluation_data: Evaluation dataset.
            
        Returns:
            Dictionary with comprehensive evaluation results.
        """
        logger.info("Starting comprehensive RAG evaluation...")
        
        # Retrieval evaluation
        logger.info("Evaluating retrieval performance...")
        retrieval_results = self.evaluate_retrieval(
            lambda q, sys: sys.retrieve(q), 
            evaluation_data, 
            rag_system
        )
        
        # End-to-end evaluation
        logger.info("Evaluating end-to-end performance...")
        e2e_results = self.evaluate_end_to_end(
            lambda q, sys: sys.answer_query(q),
            evaluation_data,
            rag_system
        )
        
        # Combine results
        comprehensive_results = {
            'retrieval': retrieval_results,
            'end_to_end': e2e_results,
            'summary': {
                'avg_precision': retrieval_results['aggregate']['avg_precision'],
                'avg_recall': retrieval_results['aggregate']['avg_recall'],
                'avg_f1': retrieval_results['aggregate']['avg_f1'],
                'avg_mrr': retrieval_results['aggregate']['avg_mrr'],
                'end_to_end_accuracy': e2e_results['accuracy']
            }
        }
        
        logger.info("Comprehensive evaluation complete.")
        logger.info(f"Results - Precision: {comprehensive_results['summary']['avg_precision']:.3f}, "
                   f"Recall: {comprehensive_results['summary']['avg_recall']:.3f}, "
                   f"F1: {comprehensive_results['summary']['avg_f1']:.3f}, "
                   f"MRR: {comprehensive_results['summary']['avg_mrr']:.3f}, "
                   f"E2E Accuracy: {comprehensive_results['summary']['end_to_end_accuracy']:.3f}")
        
        return comprehensive_results