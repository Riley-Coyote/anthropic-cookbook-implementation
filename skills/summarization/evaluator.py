"""
Evaluation framework for summarization models.

This module provides comprehensive evaluation capabilities including
ROUGE scores, LLM-based evaluation, and custom metrics for summarization quality.
"""

import json
import logging
import numpy as np
from typing import Dict, Any, List, Optional, Callable, Union
import anthropic
import os

logger = logging.getLogger(__name__)

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    logger.warning("rouge-score not available. ROUGE evaluation will be disabled.")


class SummarizationEvaluator:
    """
    Comprehensive evaluation framework for summarization models.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize evaluator.
        
        Args:
            api_key: Anthropic API key for LLM-based evaluation.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if self.api_key:
            self.client = anthropic.Anthropic(api_key=self.api_key)
        else:
            self.client = None
            logger.warning("No API key provided. LLM-based evaluation will be disabled.")
    
    def rouge_eval(self, summary: str, ground_truth: str, 
                   threshold: float = 0.3) -> Dict[str, Any]:
        """
        Evaluate summary using ROUGE scores.
        
        Args:
            summary: Generated summary to evaluate.
            ground_truth: Reference summary.
            threshold: Threshold for pass/fail determination.
            
        Returns:
            Dictionary with ROUGE scores and evaluation result.
        """
        if not ROUGE_AVAILABLE:
            return {
                "pass": False,
                "score": 0.0,
                "reason": "rouge-score package not available",
                "rouge_scores": {}
            }
        
        try:
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            scores = scorer.score(summary, ground_truth)
            
            # Extract F1 scores
            rouge_scores = {
                'rouge1': scores['rouge1'].fmeasure,
                'rouge2': scores['rouge2'].fmeasure,
                'rougeL': scores['rougeL'].fmeasure
            }
            
            # Calculate average ROUGE score
            avg_rouge = np.mean(list(rouge_scores.values()))
            
            return {
                "pass": avg_rouge >= threshold,
                "score": float(avg_rouge),
                "reason": f"Average ROUGE score: {avg_rouge:.3f} ({'above' if avg_rouge >= threshold else 'below'} threshold {threshold})",
                "rouge_scores": rouge_scores
            }
            
        except Exception as e:
            logger.error(f"Error in ROUGE evaluation: {e}")
            return {
                "pass": False,
                "score": 0.0,
                "reason": f"Error in ROUGE evaluation: {str(e)}",
                "rouge_scores": {}
            }
    
    def llm_eval(self, summary: str, original_text: str, 
                 threshold: float = 0.5) -> Dict[str, Any]:
        """
        Evaluate summary using LLM-based assessment.
        
        Args:
            summary: Generated summary to evaluate.
            original_text: Original text that was summarized.
            threshold: Threshold for pass/fail determination (normalized 0-1).
            
        Returns:
            Dictionary with LLM evaluation results.
        """
        if not self.client:
            return {
                "pass": False,
                "score": 0.0,
                "reason": "LLM client not available",
                "detailed_scores": {}
            }
        
        prompt = f"""Evaluate the following summary based on these criteria:
        1. Conciseness (1-5) - Is the summary appropriately brief while covering key points?
        2. Accuracy (1-5) - Does the summary accurately represent the original content?
        3. Completeness (1-5) - Does the summary capture all important information?
        4. Clarity (1-5) - Is the summary clear and easy to understand?
        5. Explanation - A general description of how the summary was evaluated

        Evaluation guidelines:
        1. Does the summary accurately capture the key provisions of the document?
        2. Does the summary omit any important details from the document?
        3. Does the summary contain any inaccuracies or misrepresentations?
        4. Does the summary fairly represent the document as a whole?
        5. Does the summary accurately reflect the language and tone of the document?
        6. Does the summary capture the key concepts and principles in the document?
        7. Does the summary omit any important ideas needed for decision making?
        
        Provide scores in JSON format:

        <json>
        {{
        "conciseness": <number>,
        "accuracy": <number>,
        "completeness": <number>,
        "clarity": <number>,
        "explanation": <string>
        }}
        </json>

        Original Text: {original_text}
        
        Summary to Evaluate: {summary}
        
        Evaluation (JSON format):"""
        
        try:
            response = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=1000,
                temperature=0,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<json>"}
                ],
                stop_sequences=["</json>"]
            )
            
            evaluation = json.loads(response.content[0].text)
            
            # Calculate normalized score (0-1 scale)
            numeric_scores = [v for k, v in evaluation.items() if isinstance(v, (int, float))]
            if numeric_scores:
                avg_score = sum(numeric_scores) / len(numeric_scores)
                normalized_score = avg_score / 5.0  # Normalize from 1-5 to 0-1 scale
            else:
                normalized_score = 0.0
            
            return {
                "pass": normalized_score >= threshold,
                "score": float(normalized_score),
                "reason": evaluation.get('explanation', 'LLM evaluation completed'),
                "detailed_scores": evaluation
            }
            
        except Exception as e:
            logger.error(f"Error in LLM evaluation: {e}")
            return {
                "pass": False,
                "score": 0.0,
                "reason": f"Error in LLM evaluation: {str(e)}",
                "detailed_scores": {}
            }
    
    def length_eval(self, summary: str, original_text: str, 
                   max_ratio: float = 0.3, min_ratio: float = 0.05) -> Dict[str, Any]:
        """
        Evaluate summary length appropriateness.
        
        Args:
            summary: Generated summary.
            original_text: Original text.
            max_ratio: Maximum acceptable summary-to-original ratio.
            min_ratio: Minimum acceptable summary-to-original ratio.
            
        Returns:
            Dictionary with length evaluation results.
        """
        summary_len = len(summary.split())
        original_len = len(original_text.split())
        
        if original_len == 0:
            return {
                "pass": False,
                "score": 0.0,
                "reason": "Original text is empty",
                "compression_ratio": 0.0
            }
        
        compression_ratio = summary_len / original_len
        
        # Score based on how close to optimal range (target: 0.1-0.2)
        if min_ratio <= compression_ratio <= max_ratio:
            # Score higher for being in optimal range
            optimal_min, optimal_max = 0.1, 0.2
            if optimal_min <= compression_ratio <= optimal_max:
                score = 1.0
            else:
                # Linear penalty for being outside optimal but within acceptable range
                if compression_ratio < optimal_min:
                    score = 0.7 + 0.3 * (compression_ratio - min_ratio) / (optimal_min - min_ratio)
                else:
                    score = 0.7 + 0.3 * (max_ratio - compression_ratio) / (max_ratio - optimal_max)
        else:
            score = 0.0
        
        return {
            "pass": min_ratio <= compression_ratio <= max_ratio,
            "score": float(score),
            "reason": f"Compression ratio: {compression_ratio:.3f} (target: {min_ratio}-{max_ratio})",
            "compression_ratio": compression_ratio
        }
    
    def contains_eval(self, summary: str, required_elements: List[str]) -> Dict[str, Any]:
        """
        Evaluate if summary contains required elements.
        
        Args:
            summary: Generated summary.
            required_elements: List of required elements/keywords.
            
        Returns:
            Dictionary with contains evaluation results.
        """
        summary_lower = summary.lower()
        found_elements = []
        missing_elements = []
        
        for element in required_elements:
            if element.lower() in summary_lower:
                found_elements.append(element)
            else:
                missing_elements.append(element)
        
        coverage_ratio = len(found_elements) / len(required_elements) if required_elements else 1.0
        
        return {
            "pass": len(missing_elements) == 0,
            "score": float(coverage_ratio),
            "reason": f"Found {len(found_elements)}/{len(required_elements)} required elements. Missing: {missing_elements}",
            "found_elements": found_elements,
            "missing_elements": missing_elements
        }
    
    def evaluate_summary(self, summary: str, original_text: str, 
                        ground_truth: Optional[str] = None,
                        required_elements: Optional[List[str]] = None,
                        evaluation_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Comprehensive summary evaluation using multiple metrics.
        
        Args:
            summary: Generated summary to evaluate.
            original_text: Original text that was summarized.
            ground_truth: Reference summary (if available).
            required_elements: List of required elements to check for.
            evaluation_config: Configuration for evaluation thresholds.
            
        Returns:
            Dictionary with comprehensive evaluation results.
        """
        config = evaluation_config or {}
        results = {
            "summary": summary,
            "evaluations": {}
        }
        
        # Length evaluation
        length_result = self.length_eval(
            summary, original_text,
            max_ratio=config.get("max_length_ratio", 0.3),
            min_ratio=config.get("min_length_ratio", 0.05)
        )
        results["evaluations"]["length"] = length_result
        
        # Contains evaluation
        if required_elements:
            contains_result = self.contains_eval(summary, required_elements)
            results["evaluations"]["contains"] = contains_result
        
        # ROUGE evaluation
        if ground_truth and ROUGE_AVAILABLE:
            rouge_result = self.rouge_eval(
                summary, ground_truth,
                threshold=config.get("rouge_threshold", 0.3)
            )
            results["evaluations"]["rouge"] = rouge_result
        
        # LLM evaluation
        if self.client:
            llm_result = self.llm_eval(
                summary, original_text,
                threshold=config.get("llm_threshold", 0.5)
            )
            results["evaluations"]["llm"] = llm_result
        
        # Calculate overall score
        scores = [eval_result["score"] for eval_result in results["evaluations"].values()]
        overall_score = np.mean(scores) if scores else 0.0
        
        # Overall pass if all individual evaluations pass
        overall_pass = all(eval_result["pass"] for eval_result in results["evaluations"].values())
        
        results["overall"] = {
            "pass": overall_pass,
            "score": float(overall_score),
            "num_evaluations": len(results["evaluations"])
        }
        
        return results
    
    def evaluate_summarizer(self, summarizer_func: Callable[[str], str],
                          test_cases: List[Dict[str, Any]],
                          evaluation_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Evaluate a summarization function on multiple test cases.
        
        Args:
            summarizer_func: Function that takes text and returns summary.
            test_cases: List of test case dictionaries with 'text' and optional 'ground_truth', 'required_elements'.
            evaluation_config: Configuration for evaluation thresholds.
            
        Returns:
            Dictionary with aggregate evaluation results.
        """
        logger.info(f"Evaluating summarizer on {len(test_cases)} test cases")
        
        all_results = []
        
        for i, test_case in enumerate(test_cases):
            text = test_case["text"]
            ground_truth = test_case.get("ground_truth")
            required_elements = test_case.get("required_elements")
            
            try:
                # Generate summary
                summary = summarizer_func(text)
                
                # Evaluate summary
                result = self.evaluate_summary(
                    summary, text, ground_truth, required_elements, evaluation_config
                )
                result["test_case_id"] = i
                all_results.append(result)
                
                logger.debug(f"Evaluated test case {i+1}/{len(test_cases)}")
                
            except Exception as e:
                logger.error(f"Error evaluating test case {i}: {e}")
                error_result = {
                    "test_case_id": i,
                    "summary": "",
                    "evaluations": {},
                    "overall": {"pass": False, "score": 0.0, "num_evaluations": 0},
                    "error": str(e)
                }
                all_results.append(error_result)
        
        # Aggregate results
        aggregate = self._aggregate_results(all_results)
        
        logger.info(f"Summarizer evaluation complete. Overall score: {aggregate['overall_score']:.3f}")
        return {
            "individual_results": all_results,
            "aggregate": aggregate
        }
    
    def _aggregate_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate individual evaluation results."""
        if not results:
            return {"overall_score": 0.0, "overall_pass_rate": 0.0, "evaluation_breakdown": {}}
        
        # Overall metrics
        overall_scores = [r["overall"]["score"] for r in results if "overall" in r]
        overall_passes = [r["overall"]["pass"] for r in results if "overall" in r]
        
        overall_score = np.mean(overall_scores) if overall_scores else 0.0
        overall_pass_rate = np.mean(overall_passes) if overall_passes else 0.0
        
        # Breakdown by evaluation type
        evaluation_breakdown = {}
        eval_types = set()
        for result in results:
            if "evaluations" in result:
                eval_types.update(result["evaluations"].keys())
        
        for eval_type in eval_types:
            type_scores = []
            type_passes = []
            for result in results:
                if eval_type in result.get("evaluations", {}):
                    type_scores.append(result["evaluations"][eval_type]["score"])
                    type_passes.append(result["evaluations"][eval_type]["pass"])
            
            if type_scores:
                evaluation_breakdown[eval_type] = {
                    "avg_score": np.mean(type_scores),
                    "pass_rate": np.mean(type_passes),
                    "num_cases": len(type_scores)
                }
        
        return {
            "overall_score": float(overall_score),
            "overall_pass_rate": float(overall_pass_rate),
            "num_test_cases": len(results),
            "evaluation_breakdown": evaluation_breakdown
        }