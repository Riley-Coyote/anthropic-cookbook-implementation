"""
Multiple Choice Question Answering System
=========================================

A production-ready system for generating and answering multiple choice questions
using Claude with long-context capabilities and various enhancement techniques.
"""

import re
import random
import logging
import time
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union, Tuple
from anthropic import Anthropic
from enum import Enum


class AnswerChoice(Enum):
    """Multiple choice answer options"""
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"


@dataclass
class MultipleChoiceQuestion:
    """A multiple choice question with answers"""
    question: str
    choices: Dict[AnswerChoice, str]
    correct_answer: AnswerChoice
    explanation: Optional[str] = None
    difficulty: Optional[str] = None
    category: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class QAResult:
    """Result of answering a multiple choice question"""
    question: MultipleChoiceQuestion
    selected_answer: Optional[AnswerChoice] = None
    is_correct: Optional[bool] = None
    confidence: Optional[float] = None
    reasoning: Optional[str] = None
    response_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class LongContextExperiment:
    """Configuration for long context experiments"""
    context_documents: List[str]
    target_position: str  # "beginning", "middle", "end"
    context_length_tokens: int
    use_scratchpad: bool = False
    use_examples: bool = False
    num_examples: int = 2


class MultipleChoiceQASystem:
    """
    Production-ready multiple choice QA system.
    
    Features:
    - Question generation from context
    - Long-context QA with positioning strategies
    - Scratchpad reasoning
    - Example-based prompting
    - Batch processing
    - Performance analysis
    - Context window management
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-sonnet-20240229",
        max_retries: int = 3
    ):
        """
        Initialize the MC QA system.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            max_retries: Maximum retry attempts for API calls
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def _build_qa_prompt(
        self,
        question: MultipleChoiceQuestion,
        context: Optional[str] = None,
        use_scratchpad: bool = False,
        examples: Optional[List[Tuple[str, str, AnswerChoice]]] = None
    ) -> str:
        """Build prompt for answering multiple choice questions"""
        
        prompt_parts = []
        
        # Add context if provided
        if context:
            prompt_parts.append(f"Please read the following context carefully:\n\n<context>\n{context}\n</context>\n")
        
        # Add examples if provided
        if examples:
            prompt_parts.append("Here are some example questions and answers:\n")
            for i, (example_q, example_context, example_answer) in enumerate(examples, 1):
                prompt_parts.append(f"Example {i}:")
                if example_context:
                    prompt_parts.append(f"Context: {example_context[:200]}...")
                prompt_parts.append(f"Question: {example_q}")
                prompt_parts.append(f"Answer: {example_answer.value}\n")
            prompt_parts.append("")
        
        # Add main question
        prompt_parts.append("Now, please answer the following question:")
        prompt_parts.append(f"Question: {question.question}")
        prompt_parts.append("Choices:")
        
        for choice, text in question.choices.items():
            prompt_parts.append(f"{choice.value}. {text}")
        
        # Add instructions
        if use_scratchpad:
            prompt_parts.append("\nFirst, think through your reasoning in <scratchpad> tags.")
            prompt_parts.append("Then provide your final answer by selecting the letter (A, B, C, D, or E) in <answer> tags.")
        else:
            prompt_parts.append("\nProvide your answer by selecting the letter (A, B, C, D, or E) in <answer> tags.")
        
        if context:
            prompt_parts.append("Base your answer on the provided context.")
        
        return "\n".join(prompt_parts)
    
    def _build_question_generation_prompt(
        self,
        context: str,
        num_questions: int = 5,
        difficulty: str = "medium",
        question_type: str = "factual"
    ) -> str:
        """Build prompt for generating multiple choice questions from context"""
        
        prompt = f"""Based on the following context, generate {num_questions} multiple choice questions.

<context>
{context}
</context>

Requirements:
- Difficulty level: {difficulty}
- Question type: {question_type}
- Each question should have 4 answer choices (A, B, C, D)
- Only one answer should be correct
- Include a brief explanation for the correct answer
- Questions should test comprehension of the context
- Avoid trivial questions about dates or names unless specifically relevant

Format each question as follows:
<question_1>
Question: [Your question here]
A. [Choice A]
B. [Choice B]
C. [Choice C]
D. [Choice D]
Correct Answer: [A/B/C/D]
Explanation: [Brief explanation of why this answer is correct]
</question_1>

Generate {num_questions} questions in this format."""
        
        return prompt
    
    def _parse_answer_response(self, response_text: str) -> Tuple[Optional[AnswerChoice], Optional[str]]:
        """Parse Claude's response to extract answer and reasoning"""
        
        # Extract answer
        answer_match = re.search(r'<answer>\s*([A-E])\s*</answer>', response_text, re.IGNORECASE)
        selected_answer = None
        if answer_match:
            try:
                selected_answer = AnswerChoice(answer_match.group(1).upper())
            except ValueError:
                pass
        
        # Extract reasoning/scratchpad
        reasoning_match = re.search(r'<scratchpad>(.*?)</scratchpad>', response_text, re.DOTALL | re.IGNORECASE)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else None
        
        # If no scratchpad, use the full response as reasoning
        if not reasoning:
            reasoning = response_text.strip()
        
        return selected_answer, reasoning
    
    def _parse_generated_questions(self, response_text: str) -> List[MultipleChoiceQuestion]:
        """Parse generated questions from Claude's response"""
        questions = []
        
        # Find all question blocks
        question_blocks = re.findall(r'<question_\d+>(.*?)</question_\d+>', response_text, re.DOTALL)
        
        for block in question_blocks:
            try:
                # Extract components
                question_match = re.search(r'Question:\s*(.*?)(?=\n[A-D]\.)', block, re.DOTALL)
                if not question_match:
                    continue
                
                question_text = question_match.group(1).strip()
                
                # Extract choices
                choices = {}
                for choice_letter in ['A', 'B', 'C', 'D']:
                    choice_match = re.search(f'{choice_letter}\\.\s*(.*?)(?=\n[A-D]\\.|$|Correct Answer)', block, re.DOTALL)
                    if choice_match:
                        choices[AnswerChoice(choice_letter)] = choice_match.group(1).strip()
                
                # Extract correct answer
                correct_match = re.search(r'Correct Answer:\s*([A-D])', block)
                if not correct_match:
                    continue
                
                correct_answer = AnswerChoice(correct_match.group(1))
                
                # Extract explanation
                explanation_match = re.search(r'Explanation:\s*(.*?)$', block, re.DOTALL)
                explanation = explanation_match.group(1).strip() if explanation_match else None
                
                # Create question
                if len(choices) == 4 and correct_answer in choices:
                    question = MultipleChoiceQuestion(
                        question=question_text,
                        choices=choices,
                        correct_answer=correct_answer,
                        explanation=explanation
                    )
                    questions.append(question)
                
            except Exception as e:
                self.logger.warning(f"Error parsing question block: {e}")
                continue
        
        return questions
    
    def _calculate_confidence(self, response_text: str, selected_answer: Optional[AnswerChoice]) -> float:
        """Calculate confidence based on response characteristics"""
        if not selected_answer:
            return 0.0
        
        confidence = 0.7  # Base confidence
        
        # Higher confidence indicators
        if any(phrase in response_text.lower() for phrase in ["clearly", "obviously", "definitely", "certain"]):
            confidence += 0.2
        
        # Lower confidence indicators
        if any(phrase in response_text.lower() for phrase in ["unsure", "uncertain", "might", "possibly", "unclear"]):
            confidence -= 0.3
        
        # Check if reasoning is present
        if "<scratchpad>" in response_text or len(response_text) > 50:
            confidence += 0.1
        
        return max(0.0, min(1.0, confidence))
    
    def answer_question(
        self,
        question: MultipleChoiceQuestion,
        context: Optional[str] = None,
        use_scratchpad: bool = False,
        examples: Optional[List[Tuple[str, str, AnswerChoice]]] = None
    ) -> QAResult:
        """
        Answer a multiple choice question.
        
        Args:
            question: MultipleChoiceQuestion to answer
            context: Optional context for answering
            use_scratchpad: Whether to use scratchpad reasoning
            examples: Optional examples for few-shot learning
            
        Returns:
            QAResult with answer and analysis
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"Answering question: {question.question[:100]}...")
            
            # Build prompt
            prompt = self._build_qa_prompt(question, context, use_scratchpad, examples)
            
            # Make API call with retries
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=2048,
                        temperature=0.0,  # Deterministic for QA
                        messages=[{"role": "user", "content": prompt}]
                    )
                    response_text = response.content[0].text
                    break
                except Exception as e:
                    self.logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
            
            # Parse response
            selected_answer, reasoning = self._parse_answer_response(response_text)
            
            # Calculate metrics
            is_correct = selected_answer == question.correct_answer if selected_answer else False
            confidence = self._calculate_confidence(response_text, selected_answer)
            response_time = time.time() - start_time
            
            result = QAResult(
                question=question,
                selected_answer=selected_answer,
                is_correct=is_correct,
                confidence=confidence,
                reasoning=reasoning,
                response_time=response_time,
                metadata={
                    "model_used": self.model,
                    "use_scratchpad": use_scratchpad,
                    "has_context": context is not None,
                    "has_examples": examples is not None,
                    "prompt_length": len(prompt),
                    "response_length": len(response_text)
                }
            )
            
            self.logger.info(f"Answer: {selected_answer.value if selected_answer else 'None'} "
                           f"(Correct: {is_correct}) in {response_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error answering question: {e}")
            return QAResult(
                question=question,
                selected_answer=None,
                is_correct=False,
                confidence=0.0,
                reasoning=f"Error: {str(e)}",
                response_time=time.time() - start_time
            )
    
    def generate_questions_from_context(
        self,
        context: str,
        num_questions: int = 5,
        difficulty: str = "medium",
        question_type: str = "factual"
    ) -> List[MultipleChoiceQuestion]:
        """
        Generate multiple choice questions from given context.
        
        Args:
            context: Text context to generate questions from
            num_questions: Number of questions to generate
            difficulty: Difficulty level (easy, medium, hard)
            question_type: Type of questions (factual, analytical, inferential)
            
        Returns:
            List of generated MultipleChoiceQuestion objects
        """
        try:
            self.logger.info(f"Generating {num_questions} {difficulty} {question_type} questions")
            
            # Build generation prompt
            prompt = self._build_question_generation_prompt(context, num_questions, difficulty, question_type)
            
            # Make API call
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                temperature=0.7,  # Some creativity for question generation
                messages=[{"role": "user", "content": prompt}]
            )
            
            # Parse generated questions
            questions = self._parse_generated_questions(response.content[0].text)
            
            # Add metadata
            for question in questions:
                question.difficulty = difficulty
                question.category = question_type
                question.metadata = {
                    "generated_from_context": True,
                    "context_length": len(context),
                    "generation_model": self.model
                }
            
            self.logger.info(f"Generated {len(questions)} questions successfully")
            return questions
            
        except Exception as e:
            self.logger.error(f"Error generating questions: {e}")
            return []
    
    def run_batch_qa(
        self,
        questions: List[MultipleChoiceQuestion],
        context: Optional[str] = None,
        use_scratchpad: bool = False
    ) -> List[QAResult]:
        """
        Run batch question answering.
        
        Args:
            questions: List of questions to answer
            context: Optional context for all questions
            use_scratchpad: Whether to use scratchpad reasoning
            
        Returns:
            List of QAResult objects
        """
        results = []
        
        for i, question in enumerate(questions):
            self.logger.info(f"Processing question {i+1}/{len(questions)}")
            result = self.answer_question(question, context, use_scratchpad)
            results.append(result)
        
        return results
    
    def analyze_performance(self, results: List[QAResult]) -> Dict[str, Any]:
        """Analyze performance across multiple QA results"""
        if not results:
            return {"error": "No results to analyze"}
        
        # Basic metrics
        total_questions = len(results)
        correct_answers = sum(1 for r in results if r.is_correct)
        accuracy = correct_answers / total_questions if total_questions > 0 else 0.0
        
        # Confidence analysis
        confidences = [r.confidence for r in results if r.confidence is not None]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        # Response time analysis
        response_times = [r.response_time for r in results if r.response_time is not None]
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0.0
        
        # Answer distribution
        answer_distribution = {}
        for result in results:
            if result.selected_answer:
                answer = result.selected_answer.value
                answer_distribution[answer] = answer_distribution.get(answer, 0) + 1
        
        # Correct vs incorrect confidence
        correct_confidences = [r.confidence for r in results if r.is_correct and r.confidence is not None]
        incorrect_confidences = [r.confidence for r in results if not r.is_correct and r.confidence is not None]
        
        analysis = {
            "total_questions": total_questions,
            "correct_answers": correct_answers,
            "accuracy": accuracy,
            "average_confidence": avg_confidence,
            "average_response_time": avg_response_time,
            "answer_distribution": answer_distribution,
            "confidence_analysis": {
                "correct_avg": sum(correct_confidences) / len(correct_confidences) if correct_confidences else 0.0,
                "incorrect_avg": sum(incorrect_confidences) / len(incorrect_confidences) if incorrect_confidences else 0.0
            }
        }
        
        return analysis
    
    def create_long_context_experiment(
        self,
        target_chunks: List[str],
        background_chunks: List[str],
        position: str = "middle",
        max_tokens: int = 100000
    ) -> str:
        """
        Create a long context by combining target and background chunks.
        
        Args:
            target_chunks: Chunks containing relevant information
            background_chunks: Background/distractor chunks
            position: Where to place target chunks (beginning, middle, end)
            max_tokens: Maximum context length in tokens
            
        Returns:
            Combined context string
        """
        # Simple token estimation (rough)
        def estimate_tokens(text: str) -> int:
            return len(text.split()) * 1.3  # Rough estimation
        
        # Start with target chunks
        context_parts = target_chunks.copy()
        current_tokens = sum(estimate_tokens(chunk) for chunk in context_parts)
        
        # Add background chunks until we reach the limit
        random.shuffle(background_chunks)
        for chunk in background_chunks:
            chunk_tokens = estimate_tokens(chunk)
            if current_tokens + chunk_tokens > max_tokens:
                break
            context_parts.append(chunk)
            current_tokens += chunk_tokens
        
        # Position target chunks
        if position == "beginning":
            # Target chunks are already at the beginning
            pass
        elif position == "middle":
            # Move target chunks to middle
            target_count = len(target_chunks)
            background_count = len(context_parts) - target_count
            mid_point = background_count // 2
            
            # Rearrange: first half background + target + second half background
            context_parts = (
                context_parts[target_count:target_count + mid_point] +
                target_chunks +
                context_parts[target_count + mid_point:]
            )
        elif position == "end":
            # Move target chunks to end
            background_parts = context_parts[len(target_chunks):]
            context_parts = background_parts + target_chunks
        
        return "\n\n".join(context_parts)


# Helper functions
def create_sample_question() -> MultipleChoiceQuestion:
    """Create a sample multiple choice question for testing"""
    return MultipleChoiceQuestion(
        question="What is the capital of France?",
        choices={
            AnswerChoice.A: "London",
            AnswerChoice.B: "Berlin", 
            AnswerChoice.C: "Paris",
            AnswerChoice.D: "Madrid"
        },
        correct_answer=AnswerChoice.C,
        explanation="Paris is the capital and largest city of France."
    )


def create_context_sample() -> str:
    """Create sample context for testing"""
    return """
    France is a country located in Western Europe. Its capital city is Paris, which is also
    the largest city in the country. Paris is known for its cultural landmarks such as the
    Eiffel Tower, the Louvre Museum, and Notre-Dame Cathedral. The city has a population of
    over 2 million people within the city proper and over 12 million in the metropolitan area.
    
    France has a rich history dating back thousands of years. It has been a major power in
    European and world affairs for centuries. The country is known for its contributions to
    art, philosophy, science, and cuisine. French is the official language, and the country
    is part of the European Union.
    """


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    qa_system = MultipleChoiceQASystem()
    
    # Create sample context and questions
    context = create_context_sample()
    sample_question = create_sample_question()
    
    print("Multiple Choice QA System Examples:")
    print("=" * 60)
    
    # Test question answering
    print("\n1. Basic Question Answering:")
    print("-" * 30)
    result = qa_system.answer_question(sample_question, context)
    print(f"Question: {result.question.question}")
    print(f"Selected: {result.selected_answer.value if result.selected_answer else 'None'}")
    print(f"Correct: {result.is_correct}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Response time: {result.response_time:.2f}s")
    
    # Test question generation
    print("\n2. Question Generation from Context:")
    print("-" * 30)
    try:
        generated_questions = qa_system.generate_questions_from_context(
            context, 
            num_questions=3,
            difficulty="medium"
        )
        
        for i, q in enumerate(generated_questions, 1):
            print(f"\nGenerated Question {i}: {q.question}")
            print(f"Correct Answer: {q.correct_answer.value}")
            if q.explanation:
                print(f"Explanation: {q.explanation[:100]}...")
    
    except Exception as e:
        print(f"Error generating questions: {e}")
    
    # Test with scratchpad
    print("\n3. Question Answering with Scratchpad:")
    print("-" * 30)
    scratchpad_result = qa_system.answer_question(
        sample_question, 
        context, 
        use_scratchpad=True
    )
    print(f"Selected: {scratchpad_result.selected_answer.value if scratchpad_result.selected_answer else 'None'}")
    print(f"Reasoning: {scratchpad_result.reasoning[:200] if scratchpad_result.reasoning else 'None'}...")
    
    print(f"\nNote: This example uses sample data. For real usage, provide your Anthropic API key.")