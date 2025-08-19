"""
Reasoning Utilities

This module provides utility functions for step-by-step problem solving,
validation, verification, and advanced reasoning support.
"""

import re
import json
import time
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict
import statistics

from .core import ReasoningResult, ThinkingBlock, ReasoningStep


class ValidationLevel(Enum):
    """Levels of validation thoroughness"""
    BASIC = "basic"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"


class ProblemComplexity(Enum):
    """Problem complexity levels"""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    EXPERT = "expert"


@dataclass
class ValidationResult:
    """Result of reasoning validation"""
    passed: bool
    score: float
    issues: List[str]
    recommendations: List[str]
    detailed_analysis: Dict[str, Any]


@dataclass
class DecompositionStep:
    """A step in problem decomposition"""
    step_id: int
    description: str
    dependencies: List[int]
    complexity: ProblemComplexity
    estimated_effort: float
    validation_criteria: List[str]


@dataclass
class ProblemDecomposition:
    """Complete problem decomposition"""
    original_problem: str
    steps: List[DecompositionStep]
    total_complexity: ProblemComplexity
    estimated_total_effort: float
    critical_path: List[int]


class ReasoningUtils:
    """
    Utility class for advanced reasoning support, validation, and problem decomposition.
    
    This class provides tools for:
    - Step-by-step problem decomposition
    - Reasoning validation and verification
    - Solution quality assessment
    - Performance analysis
    """
    
    def __init__(self):
        """Initialize reasoning utilities"""
        self.validation_rules = self._initialize_validation_rules()
        self.complexity_indicators = self._initialize_complexity_indicators()
    
    def _initialize_validation_rules(self) -> Dict[str, Any]:
        """Initialize validation rules for different aspects"""
        return {
            'logical_consistency': {
                'check_contradictions': True,
                'verify_premises': True,
                'validate_conclusions': True
            },
            'mathematical_accuracy': {
                'check_calculations': True,
                'verify_units': True,
                'validate_formulas': True
            },
            'completeness': {
                'all_steps_present': True,
                'no_logical_gaps': True,
                'clear_conclusion': True
            },
            'clarity': {
                'clear_explanations': True,
                'appropriate_detail_level': True,
                'good_structure': True
            }
        }
    
    def _initialize_complexity_indicators(self) -> Dict[str, List[str]]:
        """Initialize complexity indicators for problems"""
        return {
            'simple': ['basic', 'straightforward', 'simple', 'easy'],
            'moderate': ['multi-step', 'several', 'requires', 'involves'],
            'complex': ['complex', 'multiple', 'sophisticated', 'advanced'],
            'expert': ['expert-level', 'research-grade', 'cutting-edge', 'theoretical']
        }
    
    def decompose_problem(
        self,
        problem: str,
        max_steps: int = 10,
        target_complexity: ProblemComplexity = ProblemComplexity.MODERATE
    ) -> ProblemDecomposition:
        """
        Decompose a complex problem into manageable steps.
        
        Args:
            problem: Problem statement to decompose
            max_steps: Maximum number of steps
            target_complexity: Target complexity per step
            
        Returns:
            ProblemDecomposition with structured breakdown
        """
        # Analyze problem complexity
        overall_complexity = self._assess_problem_complexity(problem)
        
        # Generate decomposition steps
        steps = self._generate_decomposition_steps(problem, max_steps, target_complexity)
        
        # Calculate effort estimates
        total_effort = sum(step.estimated_effort for step in steps)
        
        # Identify critical path
        critical_path = self._identify_critical_path(steps)
        
        return ProblemDecomposition(
            original_problem=problem,
            steps=steps,
            total_complexity=overall_complexity,
            estimated_total_effort=total_effort,
            critical_path=critical_path
        )
    
    def _assess_problem_complexity(self, problem: str) -> ProblemComplexity:
        """Assess the complexity of a problem"""
        problem_lower = problem.lower()
        
        complexity_scores = {
            ProblemComplexity.SIMPLE: 0,
            ProblemComplexity.MODERATE: 0,
            ProblemComplexity.COMPLEX: 0,
            ProblemComplexity.EXPERT: 0
        }
        
        # Count complexity indicators
        for complexity, indicators in self.complexity_indicators.items():
            score = sum(1 for indicator in indicators if indicator in problem_lower)
            complexity_scores[ProblemComplexity(complexity)] = score
        
        # Additional heuristics
        word_count = len(problem.split())
        if word_count > 100:
            complexity_scores[ProblemComplexity.COMPLEX] += 1
        if word_count > 200:
            complexity_scores[ProblemComplexity.EXPERT] += 1
        
        # Count mathematical elements
        math_elements = len(re.findall(r'\d+|[+\-*/=]|\b\w+\s*=\s*\w+', problem))
        if math_elements > 5:
            complexity_scores[ProblemComplexity.MODERATE] += 1
        if math_elements > 10:
            complexity_scores[ProblemComplexity.COMPLEX] += 1
        
        # Return highest scoring complexity
        return max(complexity_scores.items(), key=lambda x: x[1])[0]
    
    def _generate_decomposition_steps(
        self,
        problem: str,
        max_steps: int,
        target_complexity: ProblemComplexity
    ) -> List[DecompositionStep]:
        """Generate decomposition steps for a problem"""
        steps = []
        
        # Basic decomposition heuristics
        if any(word in problem.lower() for word in ['analyze', 'evaluate']):
            steps.append(DecompositionStep(
                step_id=1,
                description="Understand and analyze the problem requirements",
                dependencies=[],
                complexity=ProblemComplexity.SIMPLE,
                estimated_effort=1.0,
                validation_criteria=["Problem understanding is clear", "Requirements are identified"]
            ))
        
        if any(word in problem.lower() for word in ['research', 'investigate']):
            steps.append(DecompositionStep(
                step_id=len(steps) + 1,
                description="Research relevant information and gather data",
                dependencies=[1] if steps else [],
                complexity=ProblemComplexity.MODERATE,
                estimated_effort=2.0,
                validation_criteria=["Relevant data collected", "Sources are credible"]
            ))
        
        if any(word in problem.lower() for word in ['calculate', 'compute', 'solve']):
            steps.append(DecompositionStep(
                step_id=len(steps) + 1,
                description="Perform calculations and solve equations",
                dependencies=[step.step_id for step in steps],
                complexity=ProblemComplexity.MODERATE,
                estimated_effort=2.5,
                validation_criteria=["Calculations are correct", "Units are consistent"]
            ))
        
        if any(word in problem.lower() for word in ['design', 'create', 'develop']):
            steps.append(DecompositionStep(
                step_id=len(steps) + 1,
                description="Design and develop solution",
                dependencies=[step.step_id for step in steps],
                complexity=ProblemComplexity.COMPLEX,
                estimated_effort=3.0,
                validation_criteria=["Design meets requirements", "Solution is feasible"]
            ))
        
        # Always add verification step
        steps.append(DecompositionStep(
            step_id=len(steps) + 1,
            description="Verify and validate the solution",
            dependencies=[step.step_id for step in steps],
            complexity=ProblemComplexity.SIMPLE,
            estimated_effort=1.0,
            validation_criteria=["Solution verified", "All requirements met"]
        ))
        
        # Ensure we don't exceed max_steps
        return steps[:max_steps]
    
    def _identify_critical_path(self, steps: List[DecompositionStep]) -> List[int]:
        """Identify the critical path through decomposition steps"""
        # Simple critical path: steps with highest effort and most dependencies
        critical_steps = []
        
        for step in steps:
            if (step.estimated_effort > 2.0 or 
                len(step.dependencies) > 1 or 
                step.complexity in [ProblemComplexity.COMPLEX, ProblemComplexity.EXPERT]):
                critical_steps.append(step.step_id)
        
        return critical_steps
    
    def validate_reasoning(
        self,
        result: ReasoningResult,
        validation_level: ValidationLevel = ValidationLevel.STANDARD
    ) -> ValidationResult:
        """
        Comprehensive validation of reasoning result.
        
        Args:
            result: ReasoningResult to validate
            validation_level: Thoroughness of validation
            
        Returns:
            ValidationResult with detailed analysis
        """
        issues = []
        recommendations = []
        detailed_analysis = {}
        
        # Basic validation
        basic_score = self._validate_basic_requirements(result, issues, recommendations)
        detailed_analysis['basic_validation'] = basic_score
        
        if validation_level in [ValidationLevel.STANDARD, ValidationLevel.COMPREHENSIVE]:
            # Standard validation
            logical_score = self._validate_logical_consistency(result, issues, recommendations)
            detailed_analysis['logical_consistency'] = logical_score
            
            completeness_score = self._validate_completeness(result, issues, recommendations)
            detailed_analysis['completeness'] = completeness_score
        
        if validation_level == ValidationLevel.COMPREHENSIVE:
            # Comprehensive validation
            quality_score = self._validate_reasoning_quality(result, issues, recommendations)
            detailed_analysis['reasoning_quality'] = quality_score
            
            efficiency_score = self._validate_efficiency(result, issues, recommendations)
            detailed_analysis['efficiency'] = efficiency_score
        
        # Calculate overall score
        scores = list(detailed_analysis.values())
        overall_score = sum(scores) / len(scores) if scores else 0.0
        
        # Determine if validation passed
        passed = overall_score >= 0.7 and len(issues) == 0
        
        return ValidationResult(
            passed=passed,
            score=overall_score,
            issues=issues,
            recommendations=recommendations,
            detailed_analysis=detailed_analysis
        )
    
    def _validate_basic_requirements(
        self,
        result: ReasoningResult,
        issues: List[str],
        recommendations: List[str]
    ) -> float:
        """Validate basic requirements"""
        score = 1.0
        
        if not result.final_answer.strip():
            issues.append("No final answer provided")
            score -= 0.5
        
        if len(result.final_answer) < 10:
            issues.append("Final answer too brief")
            score -= 0.2
        
        if not result.thinking_blocks:
            issues.append("No thinking process shown")
            score -= 0.3
        
        if not result.verification_passed:
            recommendations.append("Consider additional verification steps")
        
        return max(0.0, score)
    
    def _validate_logical_consistency(
        self,
        result: ReasoningResult,
        issues: List[str],
        recommendations: List[str]
    ) -> float:
        """Validate logical consistency"""
        score = 1.0
        
        # Check for contradictions in reasoning steps
        step_contents = [step['summary'] for step in result.reasoning_steps]
        
        contradiction_indicators = ['however', 'but', 'actually', 'correction']
        contradictions = sum(
            1 for content in step_contents 
            for indicator in contradiction_indicators 
            if indicator in content.lower()
        )
        
        if contradictions > 2:
            issues.append("Multiple contradictions detected in reasoning")
            score -= 0.3
        
        # Check for logical flow
        analysis_steps = [step for step in result.reasoning_steps if step['type'] == 'analysis']
        conclusion_steps = [step for step in result.reasoning_steps if step['type'] == 'conclusion']
        
        if not analysis_steps:
            issues.append("No analysis steps found")
            score -= 0.2
        
        if not conclusion_steps:
            recommendations.append("Consider adding explicit conclusion steps")
        
        return max(0.0, score)
    
    def _validate_completeness(
        self,
        result: ReasoningResult,
        issues: List[str],
        recommendations: List[str]
    ) -> float:
        """Validate completeness of reasoning"""
        score = 1.0
        
        # Check reasoning step diversity
        step_types = set(step['type'] for step in result.reasoning_steps)
        
        expected_types = {'analysis', 'conclusion'}
        missing_types = expected_types - step_types
        
        if missing_types:
            score -= 0.1 * len(missing_types)
            recommendations.append(f"Consider adding {', '.join(missing_types)} steps")
        
        # Check reasoning depth
        if len(result.reasoning_steps) < 3:
            recommendations.append("Consider more detailed reasoning steps")
            score -= 0.1
        
        return max(0.0, score)
    
    def _validate_reasoning_quality(
        self,
        result: ReasoningResult,
        issues: List[str],
        recommendations: List[str]
    ) -> float:
        """Validate quality of reasoning"""
        score = 1.0
        
        # Check confidence scores
        confidences = [step['confidence'] for step in result.reasoning_steps if 'confidence' in step]
        
        if confidences:
            avg_confidence = statistics.mean(confidences)
            if avg_confidence < 0.5:
                recommendations.append("Low confidence detected - consider additional verification")
                score -= 0.1
        
        # Check reasoning clarity
        avg_step_length = sum(
            len(step['summary']) for step in result.reasoning_steps
        ) / len(result.reasoning_steps) if result.reasoning_steps else 0
        
        if avg_step_length < 20:
            recommendations.append("Consider more detailed explanations")
            score -= 0.1
        
        return max(0.0, score)
    
    def _validate_efficiency(
        self,
        result: ReasoningResult,
        issues: List[str],
        recommendations: List[str]
    ) -> float:
        """Validate reasoning efficiency"""
        score = 1.0
        
        # Check token efficiency
        if result.total_thinking_tokens > 5000:
            recommendations.append("High token usage - consider optimizing thinking budget")
            score -= 0.1
        
        # Check processing time
        if result.processing_time > 30.0:
            recommendations.append("Long processing time - consider optimization")
            score -= 0.1
        
        return max(0.0, score)
    
    def analyze_reasoning_patterns(
        self,
        results: List[ReasoningResult]
    ) -> Dict[str, Any]:
        """
        Analyze patterns across multiple reasoning results.
        
        Args:
            results: List of reasoning results to analyze
            
        Returns:
            Dictionary with pattern analysis
        """
        if not results:
            return {"error": "No results provided"}
        
        analysis = {
            'total_results': len(results),
            'performance_metrics': {},
            'reasoning_patterns': {},
            'recommendations': []
        }
        
        # Performance metrics
        analysis['performance_metrics'] = {
            'average_processing_time': statistics.mean(r.processing_time for r in results),
            'average_thinking_tokens': statistics.mean(r.total_thinking_tokens for r in results),
            'average_confidence': statistics.mean(r.confidence_score for r in results),
            'verification_success_rate': sum(1 for r in results if r.verification_passed) / len(results)
        }
        
        # Reasoning patterns
        all_step_types = []
        for result in results:
            all_step_types.extend(step['type'] for step in result.reasoning_steps)
        
        step_type_counts = defaultdict(int)
        for step_type in all_step_types:
            step_type_counts[step_type] += 1
        
        analysis['reasoning_patterns'] = {
            'most_common_step_types': dict(step_type_counts),
            'average_steps_per_problem': statistics.mean(len(r.reasoning_steps) for r in results),
            'step_type_distribution': {
                step_type: count / len(all_step_types)
                for step_type, count in step_type_counts.items()
            }
        }
        
        # Generate recommendations
        if analysis['performance_metrics']['verification_success_rate'] < 0.8:
            analysis['recommendations'].append("Consider improving verification mechanisms")
        
        if analysis['performance_metrics']['average_confidence'] < 0.6:
            analysis['recommendations'].append("Work on building more confident reasoning")
        
        if analysis['reasoning_patterns']['average_steps_per_problem'] < 3:
            analysis['recommendations'].append("Consider more detailed reasoning steps")
        
        return analysis
    
    def compare_reasoning_approaches(
        self,
        results: Dict[str, ReasoningResult]
    ) -> Dict[str, Any]:
        """
        Compare different reasoning approaches.
        
        Args:
            results: Dictionary mapping approach names to results
            
        Returns:
            Comparison analysis
        """
        comparison = {
            'approaches': list(results.keys()),
            'metrics_comparison': {},
            'best_approach': {},
            'recommendations': {}
        }
        
        # Compare metrics
        metrics = ['processing_time', 'total_thinking_tokens', 'confidence_score']
        
        for metric in metrics:
            comparison['metrics_comparison'][metric] = {
                approach: getattr(result, metric)
                for approach, result in results.items()
            }
        
        # Identify best approaches for each metric
        for metric in metrics:
            values = comparison['metrics_comparison'][metric]
            
            if metric == 'processing_time':
                # Lower is better
                best = min(values.items(), key=lambda x: x[1])
            else:
                # Higher is better
                best = max(values.items(), key=lambda x: x[1])
            
            comparison['best_approach'][metric] = {
                'approach': best[0],
                'value': best[1]
            }
        
        # Generate recommendations
        for approach, result in results.items():
            recommendations = []
            
            if result.processing_time > 20:
                recommendations.append("Optimize for speed")
            
            if result.confidence_score < 0.6:
                recommendations.append("Improve confidence through better verification")
            
            if len(result.reasoning_steps) < 3:
                recommendations.append("Add more reasoning steps")
            
            comparison['recommendations'][approach] = recommendations
        
        return comparison


def demonstrate_reasoning_utils():
    """Demonstrate reasoning utilities"""
    utils = ReasoningUtils()
    
    # Test problem decomposition
    complex_problem = """
    Design and implement a sustainable urban transportation system that reduces
    carbon emissions by 50% while maintaining accessibility for all income levels
    and addressing traffic congestion in a city of 2 million people.
    """
    
    decomposition = utils.decompose_problem(complex_problem)
    
    print("=== Reasoning Utils Demonstration ===")
    print(f"Original Problem: {complex_problem}")
    print(f"\nDecomposition:")
    print(f"Total Complexity: {decomposition.total_complexity.value}")
    print(f"Estimated Effort: {decomposition.estimated_total_effort}")
    print(f"Critical Path: {decomposition.critical_path}")
    
    print(f"\nSteps:")
    for step in decomposition.steps:
        print(f"  Step {step.step_id}: {step.description}")
        print(f"    Complexity: {step.complexity.value}")
        print(f"    Effort: {step.estimated_effort}")
        print(f"    Dependencies: {step.dependencies}")


if __name__ == "__main__":
    demonstrate_reasoning_utils()