"""Demo script for misc tools: batch processing, caching, evals, PDF processing."""

import os
import tempfile
import logging
from pathlib import Path
from misc import BatchProcessor, CachingClient, EvaluationSystem, PDFProcessor
from misc.building_evals import GradingMethod, CodeBasedGrader
from misc.prompt_caching import ConversationHistory

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_batch_processing():
    """Demonstrate batch processing capabilities."""
    print("\n" + "="*60)
    print("BATCH PROCESSING DEMO")
    print("="*60)
    
    try:
        processor = BatchProcessor()
        
        # Create sample batch requests
        questions = [
            "What is machine learning?",
            "Explain quantum computing in simple terms",
            "What are the benefits of renewable energy?",
            "How does blockchain technology work?"
        ]
        
        requests = []
        for i, question in enumerate(questions):
            request = processor.create_simple_request(
                custom_id=f"question-{i}",
                prompt=f"Provide a concise explanation: {question}",
                max_tokens=200
            )
            requests.append(request)
        
        print(f"Created {len(requests)} batch requests")
        print("Sample request structure:")
        print(f"  Custom ID: {requests[0].custom_id}")
        print(f"  Model: {requests[0].model}")
        print(f"  Max tokens: {requests[0].max_tokens}")
        
        # Validate requests
        processor.validate_requests(requests)
        print("✓ Request validation passed")
        
        # Note: In a real scenario, you would submit and monitor the batch
        print("\nBatch submission process:")
        print("1. Submit batch → Get batch ID")
        print("2. Monitor status → Wait for completion")
        print("3. Retrieve results → Process outputs")
        print("4. Analyze performance → Generate metrics")
        
        # Simulate batch metrics
        print(f"\nSimulated batch metrics:")
        print(f"  Total requests: {len(requests)}")
        print(f"  Estimated processing time: 30-120 seconds")
        print(f"  Cost savings: ~50% vs individual requests")
        
    except Exception as e:
        print(f"Batch processing demo failed: {str(e)}")


def demo_prompt_caching():
    """Demonstrate prompt caching capabilities."""
    print("\n" + "="*60)
    print("PROMPT CACHING DEMO")
    print("="*60)
    
    try:
        # Initialize caching client
        client = CachingClient(enable_auto_caching=True)
        history = ConversationHistory()
        
        # Simulate a document-based conversation
        large_document = "x" * 2000  # Simulate large document content
        
        print(f"Document size: {len(large_document)} characters")
        print(f"Auto-caching threshold: {client.cache_threshold} characters")
        print(f"Will apply caching: {client.should_cache_content(large_document)}")
        
        # Add conversation turns
        history.add_turn("user", large_document, enable_caching=True)
        history.add_turn("user", "What is the main topic of this document?")
        
        print(f"\nConversation summary: {history.get_summary()}")
        
        # Get optimized turns for API
        optimized_turns = history.get_cache_optimized_turns()
        print(f"Optimized for caching: {len(optimized_turns)} turns")
        
        # Check for cache controls
        cache_controls = []
        for turn in optimized_turns:
            for content in turn.get('content', []):
                if isinstance(content, dict) and content.get('cache_control'):
                    cache_controls.append(content['cache_control'])
        
        print(f"Cache controls applied: {len(cache_controls)}")
        
        # Simulate metrics
        metrics = client.get_cache_metrics()
        print(f"\nCaching metrics:")
        print(f"  Cache hit rate: {metrics.cache_hit_rate:.1f}%")
        print(f"  Total cached tokens: {metrics.total_cached_tokens}")
        print(f"  Average response time: {metrics.average_response_time:.2f}s")
        
        # Performance summary
        summary = client.get_performance_summary()
        print(f"\nPerformance summary:")
        for category, data in summary.items():
            print(f"  {category}: {data}")
        
    except Exception as e:
        print(f"Prompt caching demo failed: {str(e)}")


def demo_evaluation_system():
    """Demonstrate evaluation system capabilities."""
    print("\n" + "="*60)
    print("EVALUATION SYSTEM DEMO")
    print("="*60)
    
    try:
        eval_system = EvaluationSystem()
        
        # Create sample evaluation questions
        questions = [
            eval_system.create_question(
                "math-1",
                "What is 2 + 2?",
                "4",
                category="math",
                difficulty="easy"
            ),
            eval_system.create_question(
                "math-2", 
                "What is the square root of 16?",
                "4",
                category="math",
                difficulty="easy"
            ),
            eval_system.create_question(
                "reasoning-1",
                "If all birds can fly and penguins are birds, can penguins fly?",
                "No, this is a logical fallacy. Not all birds can fly, and penguins are flightless birds.",
                category="reasoning",
                difficulty="medium"
            )
        ]
        
        print(f"Created {len(questions)} evaluation questions")
        
        # Demonstrate code-based grading
        print(f"\nCode-based grading demo:")
        code_grader = CodeBasedGrader()
        
        # Test exact matching
        score, reasoning = code_grader.grade("4", "4", questions[0])
        print(f"  Exact match test: {score} - {reasoning}")
        
        # Test contains checking
        required_phrases = ["logical fallacy", "flightless"]
        score, reasoning = code_grader.grade_contains(
            "This is a logical fallacy because penguins are flightless birds",
            required_phrases,
            questions[2]
        )
        print(f"  Contains check: {score} - {reasoning}")
        
        # Simulate full evaluation run
        print(f"\nSimulated evaluation run:")
        print(f"  Questions: {len(questions)}")
        print(f"  Categories: {set(q.category for q in questions)}")
        print(f"  Difficulty levels: {set(q.difficulty for q in questions)}")
        
        # Mock results for demonstration
        mock_results = [
            {"question_id": "math-1", "correct": True, "time": 0.5},
            {"question_id": "math-2", "correct": True, "time": 0.6}, 
            {"question_id": "reasoning-1", "correct": False, "time": 1.2}
        ]
        
        correct_count = sum(1 for r in mock_results if r["correct"])
        accuracy = correct_count / len(mock_results) * 100
        avg_time = sum(r["time"] for r in mock_results) / len(mock_results)
        
        print(f"\nMock evaluation results:")
        print(f"  Accuracy: {accuracy:.1f}%")
        print(f"  Average time: {avg_time:.2f}s")
        print(f"  Success rate: {correct_count}/{len(mock_results)}")
        
    except Exception as e:
        print(f"Evaluation system demo failed: {str(e)}")


def demo_pdf_processing():
    """Demonstrate PDF processing capabilities."""
    print("\n" + "="*60)
    print("PDF PROCESSING DEMO")
    print("="*60)
    
    try:
        processor = PDFProcessor()
        
        # Create a mock PDF file for demonstration
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
            # Write minimal PDF content
            pdf_content = b"""%PDF-1.4
1 0 obj
<<
/Type /Catalog
/Pages 2 0 R
>>
endobj
2 0 obj
<<
/Type /Pages
/Kids [3 0 R]
/Count 1
>>
endobj
3 0 obj
<<
/Type /Page
/Parent 2 0 R
/MediaBox [0 0 612 792]
>>
endobj
xref
0 4
0000000000 65535 f 
0000000010 00000 n 
0000000053 00000 n 
0000000100 00000 n 
trailer
<<
/Size 4
/Root 1 0 R
>>
startxref
150
%%EOF"""
            tmp_file.write(pdf_content)
            tmp_path = Path(tmp_file.name)
        
        try:
            print(f"Created mock PDF: {tmp_path.name}")
            print(f"File size: {tmp_path.stat().st_size} bytes")
            
            # Demonstrate processing modes
            from misc.pdf_processing import ProcessingMode
            
            modes = [
                ProcessingMode.SUMMARIZATION,
                ProcessingMode.ANALYSIS, 
                ProcessingMode.EXTRACTION,
                ProcessingMode.QUESTION_ANSWERING
            ]
            
            print(f"\nAvailable processing modes:")
            for mode in modes:
                print(f"  - {mode.value}")
            
            # Show template prompts
            print(f"\nSample prompts:")
            for mode_name, template in processor.templates.items():
                print(f"\n{mode_name.upper()}:")
                print(f"  {template[:100]}...")
            
            # Demonstrate batch processing capabilities
            print(f"\nBatch processing features:")
            print(f"  - Multiple files simultaneously")
            print(f"  - Consistent processing mode across files")
            print(f"  - Performance metrics collection")
            print(f"  - Error handling and reporting")
            
            # Document info
            print(f"\nDocument management features:")
            print(f"  - Base64 encoding for API")
            print(f"  - Document caching by hash")
            print(f"  - File size validation")
            print(f"  - Metadata tracking")
            
        finally:
            # Clean up
            tmp_path.unlink()
            print(f"\n✓ Cleaned up temporary file")
            
    except Exception as e:
        print(f"PDF processing demo failed: {str(e)}")


def main():
    """Run all misc tool demos."""
    try:
        demo_batch_processing()
        demo_prompt_caching()
        demo_evaluation_system()
        demo_pdf_processing()
        
        print("\n" + "="*60)
        print("All misc tools demos completed!")
        print("="*60)
        print("\nNote: These demos show the structure and capabilities.")
        print("Set ANTHROPIC_API_KEY to test with real API calls.")
        
    except Exception as e:
        logger.error(f"Demo failed: {str(e)}")
        print(f"\nDemo failed: {str(e)}")


if __name__ == "__main__":
    main()