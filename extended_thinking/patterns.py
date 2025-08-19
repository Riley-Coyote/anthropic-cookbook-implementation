"""
Thinking Patterns Implementation

This module provides structured reasoning patterns for different types of problems,
including mathematical reasoning, logical analysis, creative problem solving,
and verification mechanisms.
"""

import re
from typing import Dict, List, Optional, Any, Tuple, Protocol
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod

from .core import ExtendedThinking, ReasoningResult, ReasoningStep


class ProblemType(Enum):
    """Types of problems for pattern-specific reasoning"""
    MATHEMATICAL = "mathematical"
    LOGICAL = "logical"
    CREATIVE = "creative"
    ANALYTICAL = "analytical"
    ETHICAL = "ethical"
    SCIENTIFIC = "scientific"


class PatternStrategy(Protocol):
    """Protocol for reasoning pattern strategies"""
    
    def analyze_problem(self, prompt: str) -> Dict[str, Any]:
        """Analyze the problem to determine approach"""
        ...
    
    def generate_instructions(self, analysis: Dict[str, Any]) -> str:
        """Generate specific instructions for this pattern"""
        ...
    
    def verify_result(self, result: ReasoningResult) -> Tuple[bool, str]:
        """Verify the reasoning result for this pattern"""
        ...


@dataclass
class PatternConfig:
    """Configuration for a reasoning pattern"""
    name: str
    description: str
    thinking_budget: int
    verification_steps: List[str]
    example_prompts: List[str]


class MathematicalPattern:
    """Reasoning pattern for mathematical problems"""
    
    def analyze_problem(self, prompt: str) -> Dict[str, Any]:
        """Analyze mathematical problem characteristics"""
        analysis = {
            'has_numbers': bool(re.search(r'\d+', prompt)),
            'has_operations': bool(re.search(r'[+\-*/=]', prompt)),
            'has_variables': bool(re.search(r'\b[a-z]\b', prompt)),
            'is_word_problem': len(prompt.split()) > 10,
            'requires_calculation': any(word in prompt.lower() for word in 
                ['calculate', 'solve', 'find', 'compute', 'determine']),
        }
        
        analysis['complexity'] = sum([
            analysis['has_numbers'],
            analysis['has_operations'], 
            analysis['has_variables'],
            analysis['is_word_problem'],
            analysis['requires_calculation']
        ]) / 5.0
        
        return analysis
    
    def generate_instructions(self, analysis: Dict[str, Any]) -> str:
        """Generate instructions for mathematical reasoning"""
        base_instructions = """
        When solving this mathematical problem, please:
        1. First identify what is being asked
        2. List all given information and constraints
        3. Break down the problem into steps
        4. Show all calculations clearly
        5. Check your work by verifying the solution
        6. State your final answer clearly
        """
        
        if analysis['is_word_problem']:
            base_instructions += """
        7. Since this is a word problem, carefully translate the narrative into mathematical expressions
        8. Identify any potential misdirection or trick elements
        """
        
        if analysis['complexity'] > 0.6:
            base_instructions += """
        9. This appears to be a complex problem - take extra care with each step
        10. Consider multiple approaches if the first doesn't work
        """
        
        return base_instructions
    
    def verify_result(self, result: ReasoningResult) -> Tuple[bool, str]:
        """Verify mathematical reasoning"""
        final_answer = result.final_answer.lower()
        
        # Check for mathematical elements in the answer
        has_calculation = any(step['type'] in ['analysis', 'verification'] 
                            for step in result.reasoning_steps)
        has_final_number = bool(re.search(r'\d+', result.final_answer))
        shows_work = len(result.reasoning_steps) >= 3
        
        if not has_calculation:
            return False, "No mathematical reasoning detected"
        if not shows_work:
            return False, "Insufficient reasoning steps shown"
        
        return True, "Mathematical reasoning verified"


class LogicalPattern:
    """Reasoning pattern for logical problems and puzzles"""
    
    def analyze_problem(self, prompt: str) -> Dict[str, Any]:
        """Analyze logical problem characteristics"""
        logical_keywords = ['if', 'then', 'because', 'therefore', 'assume', 'given that']
        puzzle_indicators = ['puzzle', 'riddle', 'paradox', 'logic']
        
        analysis = {
            'has_conditionals': any(word in prompt.lower() for word in logical_keywords),
            'is_puzzle': any(word in prompt.lower() for word in puzzle_indicators),
            'has_premises': prompt.count('.') > 2,  # Multiple statements
            'requires_inference': any(word in prompt.lower() for word in 
                ['conclude', 'infer', 'deduce', 'implies']),
        }
        
        analysis['complexity'] = sum(analysis.values()) / len(analysis)
        return analysis
    
    def generate_instructions(self, analysis: Dict[str, Any]) -> str:
        """Generate instructions for logical reasoning"""
        instructions = """
        When approaching this logical problem, please:
        1. Identify all premises and assumptions
        2. Look for logical connections and implications
        3. Consider what can be directly concluded vs. inferred
        4. Check for logical fallacies or contradictions
        5. Build your reasoning step by step
        6. Test your conclusion against the premises
        """
        
        if analysis['is_puzzle']:
            instructions += """
        7. This appears to be a logic puzzle - look for misdirection or trick elements
        8. Consider alternative interpretations of the problem statement
        """
        
        return instructions
    
    def verify_result(self, result: ReasoningResult) -> Tuple[bool, str]:
        """Verify logical reasoning"""
        has_premises = any('premise' in step['summary'].lower() or 'given' in step['summary'].lower()
                          for step in result.reasoning_steps)
        has_conclusion = any(step['type'] == 'conclusion' for step in result.reasoning_steps)
        
        if not has_premises:
            return False, "No clear identification of premises"
        if not has_conclusion:
            return False, "No clear logical conclusion"
            
        return True, "Logical reasoning structure verified"


class CreativePattern:
    """Reasoning pattern for creative and open-ended problems"""
    
    def analyze_problem(self, prompt: str) -> Dict[str, Any]:
        """Analyze creative problem characteristics"""
        creative_indicators = ['create', 'design', 'imagine', 'brainstorm', 'innovative']
        open_ended = ['how might', 'what if', 'alternatives', 'possibilities']
        
        analysis = {
            'is_creative': any(word in prompt.lower() for word in creative_indicators),
            'is_open_ended': any(phrase in prompt.lower() for phrase in open_ended),
            'requires_examples': 'example' in prompt.lower() or 'instance' in prompt.lower(),
            'multiple_solutions': any(word in prompt.lower() for word in 
                ['options', 'alternatives', 'ways', 'approaches']),
        }
        
        analysis['complexity'] = sum(analysis.values()) / len(analysis)
        return analysis
    
    def generate_instructions(self, analysis: Dict[str, Any]) -> str:
        """Generate instructions for creative reasoning"""
        instructions = """
        When tackling this creative problem, please:
        1. Explore multiple perspectives and approaches
        2. Consider unconventional or innovative solutions
        3. Build on ideas progressively
        4. Evaluate the feasibility and impact of ideas
        5. Provide concrete examples where helpful
        6. Consider both immediate and long-term implications
        """
        
        if analysis['multiple_solutions']:
            instructions += """
        7. Generate several alternative solutions
        8. Compare and contrast different approaches
        """
        
        return instructions
    
    def verify_result(self, result: ReasoningResult) -> Tuple[bool, str]:
        """Verify creative reasoning"""
        has_exploration = len(result.reasoning_steps) >= 4
        has_examples = 'example' in result.final_answer.lower()
        shows_creativity = any(word in result.final_answer.lower() 
                             for word in ['innovative', 'creative', 'novel', 'unique'])
        
        if not has_exploration:
            return False, "Insufficient exploration of ideas"
            
        return True, "Creative reasoning approach verified"


class ThinkingPatterns:
    """
    Advanced reasoning patterns for different types of problems.
    
    This class automatically detects problem types and applies appropriate
    reasoning strategies for optimal results.
    """
    
    def __init__(self, extended_thinking: Optional[ExtendedThinking] = None):
        """
        Initialize with patterns and strategies.
        
        Args:
            extended_thinking: ExtendedThinking instance to use
        """
        self.thinking = extended_thinking or ExtendedThinking()
        
        # Initialize pattern strategies
        self.patterns = {
            ProblemType.MATHEMATICAL: MathematicalPattern(),
            ProblemType.LOGICAL: LogicalPattern(),
            ProblemType.CREATIVE: CreativePattern(),
        }
        
        # Pattern configurations
        self.configs = {
            ProblemType.MATHEMATICAL: PatternConfig(
                name="Mathematical Reasoning",
                description="Step-by-step mathematical problem solving",
                thinking_budget=2000,
                verification_steps=["calculation_check", "unit_verification", "reasonableness_check"],
                example_prompts=["Solve for x: 2x + 5 = 13", "A train travels 120 miles in 2 hours..."]
            ),
            ProblemType.LOGICAL: PatternConfig(
                name="Logical Analysis",
                description="Structured logical reasoning and deduction",
                thinking_budget=2500,
                verification_steps=["premise_validation", "inference_check", "conclusion_verification"],
                example_prompts=["All birds can fly. Penguins are birds...", "If A then B, A is true..."]
            ),
            ProblemType.CREATIVE: PatternConfig(
                name="Creative Problem Solving", 
                description="Innovative and multi-perspective thinking",
                thinking_budget=3000,
                verification_steps=["feasibility_check", "creativity_assessment", "completeness_review"],
                example_prompts=["Design a solution for...", "How might we improve..."]
            )
        }
    
    def detect_problem_type(self, prompt: str) -> ProblemType:
        """
        Automatically detect the type of problem from the prompt.
        
        Args:
            prompt: Input prompt to analyze
            
        Returns:
            Detected ProblemType
        """
        prompt_lower = prompt.lower()
        
        # Mathematical indicators
        math_indicators = ['calculate', 'solve', 'equation', 'formula', 'number', 'percent']
        if any(indicator in prompt_lower for indicator in math_indicators):
            return ProblemType.MATHEMATICAL
        
        # Logical indicators  
        logic_indicators = ['if', 'then', 'therefore', 'because', 'assume', 'conclude']
        if any(indicator in prompt_lower for indicator in logic_indicators):
            return ProblemType.LOGICAL
        
        # Creative indicators
        creative_indicators = ['create', 'design', 'brainstorm', 'innovative', 'imagine']
        if any(indicator in prompt_lower for indicator in creative_indicators):
            return ProblemType.CREATIVE
        
        # Default to analytical for general reasoning
        return ProblemType.ANALYTICAL
    
    def apply_pattern(
        self,
        prompt: str,
        problem_type: Optional[ProblemType] = None,
        custom_instructions: Optional[str] = None
    ) -> ReasoningResult:
        """
        Apply appropriate reasoning pattern to solve a problem.
        
        Args:
            prompt: Problem to solve
            problem_type: Specific problem type (auto-detected if None)
            custom_instructions: Additional custom instructions
            
        Returns:
            ReasoningResult with pattern-specific analysis
        """
        # Detect problem type if not provided
        if problem_type is None:
            problem_type = self.detect_problem_type(prompt)
        
        # Get pattern strategy
        pattern = self.patterns.get(problem_type)
        if not pattern:
            # Fall back to general reasoning
            return self.thinking.think_and_respond(prompt, custom_instructions=custom_instructions)
        
        # Analyze problem with pattern
        analysis = pattern.analyze_problem(prompt)
        
        # Generate pattern-specific instructions
        pattern_instructions = pattern.generate_instructions(analysis)
        
        # Combine with custom instructions
        if custom_instructions:
            full_instructions = f"{pattern_instructions}\n\nAdditional Instructions:\n{custom_instructions}"
        else:
            full_instructions = pattern_instructions
        
        # Configure thinking budget based on pattern
        config = self.configs[problem_type]
        original_budget = self.thinking.thinking_budget
        self.thinking.thinking_budget = config.thinking_budget
        
        try:
            # Apply extended thinking with pattern
            result = self.thinking.think_and_respond(prompt, custom_instructions=full_instructions)
            
            # Verify result with pattern
            verification_passed, verification_message = pattern.verify_result(result)
            
            # Update result with pattern verification
            result.verification_passed = result.verification_passed and verification_passed
            
            # Add pattern analysis to result
            if hasattr(result, 'pattern_analysis'):
                result.pattern_analysis = {
                    'problem_type': problem_type.value,
                    'pattern_config': config.name,
                    'analysis': analysis,
                    'verification_message': verification_message
                }
            
            return result
            
        finally:
            # Restore original thinking budget
            self.thinking.thinking_budget = original_budget
    
    def compare_patterns(self, prompt: str, patterns: List[ProblemType]) -> Dict[ProblemType, ReasoningResult]:
        """
        Apply multiple patterns to the same problem for comparison.
        
        Args:
            prompt: Problem to solve
            patterns: List of patterns to apply
            
        Returns:
            Dictionary mapping patterns to their results
        """
        results = {}
        
        for pattern_type in patterns:
            try:
                result = self.apply_pattern(prompt, problem_type=pattern_type)
                results[pattern_type] = result
            except Exception as e:
                # Continue with other patterns if one fails
                print(f"Pattern {pattern_type.value} failed: {e}")
                continue
        
        return results
    
    def get_pattern_recommendations(self, prompt: str) -> Dict[str, Any]:
        """
        Get recommendations for which patterns to use.
        
        Args:
            prompt: Prompt to analyze
            
        Returns:
            Dictionary with pattern recommendations
        """
        detected_type = self.detect_problem_type(prompt)
        
        recommendations = {
            'primary_pattern': detected_type.value,
            'confidence': 0.8,  # Could be enhanced with ML model
            'alternative_patterns': [],
            'reasoning': f"Detected as {detected_type.value} based on keywords and structure"
        }
        
        # Suggest alternatives based on prompt characteristics
        prompt_lower = prompt.lower()
        
        if 'creative' in prompt_lower and detected_type != ProblemType.CREATIVE:
            recommendations['alternative_patterns'].append(ProblemType.CREATIVE.value)
        
        if any(word in prompt_lower for word in ['analyze', 'examine', 'evaluate']):
            if ProblemType.ANALYTICAL.value not in recommendations['alternative_patterns']:
                recommendations['alternative_patterns'].append(ProblemType.ANALYTICAL.value)
        
        return recommendations


def demonstrate_pattern_usage():
    """Demonstrate different thinking patterns"""
    patterns = ThinkingPatterns()
    
    test_problems = [
        ("Solve for x: 2x + 5 = 13", ProblemType.MATHEMATICAL),
        ("If all cats are mammals and all mammals are animals, what can we conclude about cats?", ProblemType.LOGICAL),
        ("Design an innovative solution for reducing plastic waste in oceans", ProblemType.CREATIVE),
    ]
    
    print("=== Thinking Patterns Demonstration ===\n")
    
    for prompt, expected_type in test_problems:
        print(f"Problem: {prompt}")
        
        # Auto-detect pattern
        detected_type = patterns.detect_problem_type(prompt)
        print(f"Detected Type: {detected_type.value}")
        print(f"Expected Type: {expected_type.value}")
        print(f"Match: {'✓' if detected_type == expected_type else '✗'}")
        
        # Get recommendations
        recommendations = patterns.get_pattern_recommendations(prompt)
        print(f"Recommendations: {recommendations}")
        
        print("-" * 50)


if __name__ == "__main__":
    demonstrate_pattern_usage()