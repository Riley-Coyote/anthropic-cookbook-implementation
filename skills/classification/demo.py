"""
Demonstration script for insurance ticket classification.

This script shows how to use the classification implementations
with sample data and provides performance comparisons.
"""

import os
import logging
from typing import Dict, Any

from .classifier import SimpleClassifier, RAGClassifier, RAGChainOfThoughtClassifier
from .evaluator import ClassificationEvaluator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_data():
    """Create sample insurance ticket data for demonstration."""
    training_data = [
        {"text": "I received my monthly premium statement and noticed an unexpected charge. Can you explain what this fee is for?", "label": "Billing Inquiries"},
        {"text": "I want to increase my coverage limits on my homeowner's policy. How do I go about doing this?", "label": "Policy Administration"},
        {"text": "I need to file a claim for a car accident that happened last week. What documents do I need to provide?", "label": "Claims Assistance"},
        {"text": "Does my auto insurance cover rental cars while my car is being repaired after an accident?", "label": "Coverage Explanations"},
        {"text": "I'm interested in getting a quote for life insurance. What information do you need from me?", "label": "Quotes and Proposals"},
        {"text": "I forgot my online account password and need to reset it. Can you help me with this?", "label": "Account Management"},
        {"text": "I was charged a late fee but I'm sure I paid my premium on time. Can you investigate this?", "label": "Billing Disputes"},
        {"text": "My claim was denied but I believe it should be covered. How can I appeal this decision?", "label": "Claims Disputes"},
        {"text": "What's the difference between comprehensive and collision coverage for auto insurance?", "label": "Policy Comparisons"},
        {"text": "What are your business hours and how can I reach customer service?", "label": "General Inquiries"},
        {"text": "My premium went up after my renewal. Can you explain why this happened?", "label": "Billing Inquiries"},
        {"text": "I need to remove my teenage driver from my policy since they moved out. How do I do this?", "label": "Policy Administration"},
        {"text": "What is the status of my claim that I filed two weeks ago?", "label": "Claims Assistance"},
        {"text": "Are there any discounts available if I bundle my auto and home insurance?", "label": "Quotes and Proposals"},
        {"text": "How do I update my contact information in your system?", "label": "Account Management"}
    ]
    
    test_data = [
        {"text": "I just got my auto policy renewal bill and the cost seems to be more than what I usually pay. Could you explain the reason for the increase?", "label": "Billing Inquiries"},
        {"text": "I was in a minor fender bender yesterday. Do I need to report this to you even if there's no damage to my car?", "label": "Claims Assistance"},
        {"text": "I'm thinking about switching insurance companies. Can you give me a quote to compare with my current provider?", "label": "Quotes and Proposals"},
        {"text": "My policy is up for renewal next month. Can I make changes to my coverage before it renews?", "label": "Policy Administration"},
        {"text": "I see a charge on my statement that I don't recognize. Can you help me understand what it's for?", "label": "Billing Inquiries"}
    ]
    
    return training_data, test_data


def run_classification_demo():
    """Run a comprehensive classification demonstration."""
    logger.info("Starting Insurance Ticket Classification Demo")
    
    # Check for API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Using mock responses for demo.")
        return run_mock_demo()
    
    # Create sample data
    training_data, test_data = create_sample_data()
    test_texts = [item["text"] for item in test_data]
    test_labels = [item["label"] for item in test_data]
    
    logger.info(f"Training data: {len(training_data)} samples")
    logger.info(f"Test data: {len(test_data)} samples")
    
    # Initialize evaluator
    evaluator = ClassificationEvaluator(max_concurrent_requests=1)
    
    # Test classifiers
    classifiers = {}
    
    try:
        # Simple Classifier
        logger.info("Initializing Simple Classifier...")
        simple_classifier = SimpleClassifier()
        classifiers["Simple"] = simple_classifier.classify
        
        # RAG Classifier
        logger.info("Initializing RAG Classifier...")
        rag_classifier = RAGClassifier()
        rag_classifier.load_training_data(training_data)
        classifiers["RAG"] = rag_classifier.classify
        
        # RAG Chain of Thought Classifier
        logger.info("Initializing RAG Chain of Thought Classifier...")
        rag_cot_classifier = RAGChainOfThoughtClassifier()
        rag_cot_classifier.load_training_data(training_data)
        classifiers["RAG + CoT"] = rag_cot_classifier.classify
        
        # Compare all classifiers
        logger.info("Comparing classifiers...")
        comparison_results = evaluator.compare_classifiers(test_texts, test_labels, classifiers)
        
        # Detailed evaluation of best classifier
        best_classifier_name = comparison_results.iloc[0]['Classifier']
        best_classifier = classifiers[best_classifier_name]
        
        logger.info(f"Running detailed evaluation of best classifier: {best_classifier_name}")
        detailed_results = evaluator.evaluate(test_texts, test_labels, best_classifier)
        
        # Print detailed results
        evaluator.print_classification_report(detailed_results)
        
        # Analyze errors
        error_analysis = evaluator.analyze_errors(detailed_results)
        if not error_analysis.empty:
            logger.info("Sample misclassified examples:")
            for _, error in error_analysis.head(3).iterrows():
                logger.info(f"Text: {error['text'][:100]}...")
                logger.info(f"True: {error['true_label']}, Predicted: {error['predicted_label']}")
                logger.info("-" * 50)
        
        return detailed_results
        
    except Exception as e:
        logger.error(f"Error during classification demo: {e}")
        return None


def run_mock_demo():
    """Run a demonstration with mock responses."""
    logger.info("Running mock classification demo...")
    
    training_data, test_data = create_sample_data()
    test_texts = [item["text"] for item in test_data]
    test_labels = [item["label"] for item in test_data]
    
    # Simple mock classifier based on keywords
    def mock_classifier(text):
        text_lower = text.lower()
        if any(word in text_lower for word in ['bill', 'premium', 'charge', 'cost', 'pay']):
            return "Billing Inquiries"
        elif any(word in text_lower for word in ['claim', 'file', 'accident', 'damage']):
            return "Claims Assistance"
        elif any(word in text_lower for word in ['quote', 'compare', 'switch']):
            return "Quotes and Proposals"
        elif any(word in text_lower for word in ['policy', 'coverage', 'change', 'renew']):
            return "Policy Administration"
        else:
            return "General Inquiries"
    
    evaluator = ClassificationEvaluator()
    results = evaluator.evaluate(test_texts, test_labels, mock_classifier)
    
    logger.info("Mock Classification Results:")
    evaluator.print_classification_report(results)
    
    return results


def demonstrate_single_classification():
    """Demonstrate classification of a single text."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Skipping single classification demo.")
        return
    
    sample_text = "I received my bill this month and there's a charge I don't understand. Can you help me figure out what this fee is for?"
    
    try:
        classifier = SimpleClassifier()
        result = classifier.classify(sample_text)
        
        logger.info("Single Classification Demo:")
        logger.info(f"Text: {sample_text}")
        logger.info(f"Predicted Category: {result}")
        
    except Exception as e:
        logger.error(f"Error in single classification: {e}")


if __name__ == "__main__":
    # Run the demonstration
    print("=" * 60)
    print("Insurance Ticket Classification Demo")
    print("=" * 60)
    
    # Single classification demo
    demonstrate_single_classification()
    print("\n" + "=" * 60)
    
    # Full comparison demo
    results = run_classification_demo()
    
    if results:
        print(f"\nDemo completed successfully!")
        print(f"Final accuracy: {results['accuracy']:.3f}")
    else:
        print("\nDemo completed with mock data only.")
    
    print("=" * 60)