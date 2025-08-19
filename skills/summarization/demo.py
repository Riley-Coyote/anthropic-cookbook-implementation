"""
Demonstration script for legal document summarization.

This script shows how to use the summarization implementations
with sample documents and provides performance comparisons.
"""

import os
import logging
from typing import List, Dict, Any

from .summarizer import (
    BasicSummarizer, GuidedSummarizer, DomainSpecificSummarizer, 
    MetaSummarizer, parse_xml_sections
)
from .document_processor import DocumentProcessor
from .rag_summarizer import SummaryIndexedDocuments
from .evaluator import SummarizationEvaluator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_documents():
    """Create sample legal documents for demonstration."""
    
    sublease_agreement = """
    SUBLEASE AGREEMENT
    
    This Sublease Agreement is entered into on January 1, 2024, between:
    
    SUBLESSOR: TechCorp Innovations, LLC, a Delaware limited liability company
    SUBLESSEE: StartupVentures Inc., a California corporation
    ORIGINAL LESSOR: Metropolitan Properties Group
    
    PROPERTY DETAILS:
    Address: 1500 Innovation Drive, Suite 200, San Francisco, CA 94107
    Description: Approximately 5,000 square feet of modern office space
    Permitted Use: General office operations and software development
    
    TERM AND RENT:
    Start Date: February 1, 2024
    End Date: January 31, 2027 (3 years)
    Monthly Rent: $25,000 for Year 1, increasing 3% annually
    Security Deposit: $50,000
    
    RESPONSIBILITIES:
    - Sublessee responsible for utilities, internet, and phone services
    - Sublessor maintains building insurance and structural repairs
    - Sublessee responsible for interior maintenance and improvements
    
    SPECIAL PROVISIONS:
    - Parking: 15 dedicated spaces included
    - Conference room access: Shared with Sublessor during business hours
    - Assignment requires written consent from Original Lessor
    - Option to extend for additional 2-year term with 6 months notice
    """
    
    contract_agreement = """
    SOFTWARE DEVELOPMENT AGREEMENT
    
    This Agreement is made on March 15, 2024, between:
    
    CLIENT: Global Finance Solutions, Inc.
    DEVELOPER: CodeCraft Technologies, LLC
    
    SCOPE OF WORK:
    Development of custom financial reporting dashboard with the following features:
    - Real-time data visualization
    - Multi-user access controls
    - Integration with existing ERP systems
    - Mobile-responsive design
    
    TIMELINE:
    Project Start: April 1, 2024
    Phase 1 Delivery: June 30, 2024
    Final Delivery: September 30, 2024
    
    PAYMENT TERMS:
    Total Contract Value: $150,000
    Payment Schedule:
    - 25% upon signing ($37,500)
    - 50% upon Phase 1 completion ($75,000)
    - 25% upon final delivery ($37,500)
    
    INTELLECTUAL PROPERTY:
    - Client owns all custom code and documentation
    - Developer retains rights to general methodologies and frameworks
    - Third-party components subject to their respective licenses
    
    TERMINATION:
    Either party may terminate with 30 days written notice
    Client responsible for payment of work completed prior to termination
    """
    
    return {
        "sublease": sublease_agreement,
        "contract": contract_agreement
    }


def demonstrate_basic_summarization():
    """Demonstrate basic summarization capabilities."""
    logger.info("=== Basic Summarization Demo ===")
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Using mock demonstration.")
        return demonstrate_mock_summarization()
    
    documents = create_sample_documents()
    
    try:
        # Basic Summarizer
        basic_summarizer = BasicSummarizer()
        basic_summary = basic_summarizer.summarize(documents["sublease"], max_tokens=500)
        
        logger.info("Basic Summarization Result:")
        logger.info("-" * 50)
        logger.info(basic_summary)
        logger.info("-" * 50)
        
        return basic_summary
        
    except Exception as e:
        logger.error(f"Error in basic summarization: {e}")
        return None


def demonstrate_guided_summarization():
    """Demonstrate guided summarization with focus areas."""
    logger.info("\n=== Guided Summarization Demo ===")
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Skipping guided demo.")
        return None
    
    documents = create_sample_documents()
    
    try:
        # Guided Summarizer with custom focus areas
        focus_areas = [
            "Parties involved and their roles",
            "Financial terms and payment schedules", 
            "Key dates and timelines",
            "Rights and responsibilities",
            "Termination and special clauses"
        ]
        
        guided_summarizer = GuidedSummarizer(focus_areas=focus_areas)
        guided_summary = guided_summarizer.summarize(documents["contract"], max_tokens=600)
        
        logger.info("Guided Summarization Result:")
        logger.info("-" * 50)
        logger.info(guided_summary)
        logger.info("-" * 50)
        
        return guided_summary
        
    except Exception as e:
        logger.error(f"Error in guided summarization: {e}")
        return None


def demonstrate_domain_specific_summarization():
    """Demonstrate domain-specific summarization."""
    logger.info("\n=== Domain-Specific Summarization Demo ===")
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Skipping domain-specific demo.")
        return None
    
    documents = create_sample_documents()
    
    try:
        # Sublease-specific summarizer
        sublease_summarizer = DomainSpecificSummarizer(document_type="sublease")
        sublease_summary = sublease_summarizer.summarize(documents["sublease"], max_tokens=700)
        
        logger.info("Domain-Specific Sublease Summary:")
        logger.info("-" * 50)
        logger.info(sublease_summary)
        logger.info("-" * 50)
        
        # Parse structured output
        sections = parse_xml_sections(sublease_summary)
        if sections:
            logger.info("\nParsed Sections:")
            for section_name, items in sections.items():
                logger.info(f"\n{section_name.title()}:")
                for item in items[:3]:  # Show first 3 items
                    logger.info(f"  • {item}")
        
        return sublease_summary
        
    except Exception as e:
        logger.error(f"Error in domain-specific summarization: {e}")
        return None


def demonstrate_meta_summarization():
    """Demonstrate meta-summarization for long documents."""
    logger.info("\n=== Meta-Summarization Demo ===")
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Skipping meta-summarization demo.")
        return None
    
    # Create a longer document by combining and expanding
    documents = create_sample_documents()
    long_document = documents["sublease"] + "\n\n" + documents["contract"] + "\n\n"
    long_document += """
    ADDITIONAL TERMS AND CONDITIONS:
    
    This agreement includes additional provisions regarding data security,
    compliance requirements, and operational procedures that must be followed
    by all parties involved in the execution of this contract.
    """ * 3  # Make it longer
    
    try:
        # Meta-summarizer with small chunk size to force chunking
        meta_summarizer = MetaSummarizer(chunk_size=500)  # Small chunks for demo
        meta_summary = meta_summarizer.summarize(long_document, max_tokens=800)
        
        logger.info("Meta-Summarization Result:")
        logger.info("-" * 50)
        logger.info(meta_summary)
        logger.info("-" * 50)
        
        return meta_summary
        
    except Exception as e:
        logger.error(f"Error in meta-summarization: {e}")
        return None


def demonstrate_rag_summarization():
    """Demonstrate RAG-based summarization."""
    logger.info("\n=== RAG Summarization Demo ===")
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.warning("ANTHROPIC_API_KEY not set. Skipping RAG demo.")
        return None
    
    documents = create_sample_documents()
    
    try:
        # Initialize RAG system
        rag = SummaryIndexedDocuments()
        
        # Add documents
        rag.add_document("sublease_001", documents["sublease"])
        rag.add_document("contract_001", documents["contract"])
        
        # Generate summaries
        rag.generate_summaries(document_type="legal")
        
        # Query the system
        queries = [
            "What are the payment terms and financial obligations?",
            "What property is being subleased and what are the details?",
            "What are the termination conditions?"
        ]
        
        for query in queries:
            logger.info(f"\nQuery: {query}")
            result = rag.query(query, top_k=2, extract_clauses=True)
            
            logger.info("Top ranked documents:")
            for doc_id, score in result["ranked_documents"]:
                logger.info(f"  • {doc_id}: {score:.1f}/10")
            
            if result["clauses"]:
                logger.info("Relevant clauses:")
                for i, clause in enumerate(result["clauses"][:2], 1):
                    logger.info(f"  {i}. {clause[:100]}...")
        
        return result
        
    except Exception as e:
        logger.error(f"Error in RAG summarization: {e}")
        return None


def demonstrate_evaluation():
    """Demonstrate summarization evaluation."""
    logger.info("\n=== Evaluation Demo ===")
    
    documents = create_sample_documents()
    
    # Create mock summarizer for demonstration
    def mock_summarizer(text):
        return "This is a mock summary that captures key points from the document including parties, terms, and conditions."
    
    # Initialize evaluator
    evaluator = SummarizationEvaluator()
    
    # Create test cases
    test_cases = [
        {
            "text": documents["sublease"],
            "required_elements": ["TechCorp", "StartupVentures", "office space", "monthly rent"],
            "ground_truth": "Sample reference summary for comparison..."
        },
        {
            "text": documents["contract"],
            "required_elements": ["Global Finance", "CodeCraft", "dashboard", "payment"],
            "ground_truth": "Sample reference summary for contract..."
        }
    ]
    
    # Evaluate the mock summarizer
    results = evaluator.evaluate_summarizer(mock_summarizer, test_cases)
    
    logger.info("Evaluation Results:")
    logger.info("-" * 50)
    logger.info(f"Overall Score: {results['aggregate']['overall_score']:.3f}")
    logger.info(f"Pass Rate: {results['aggregate']['overall_pass_rate']:.1%}")
    logger.info(f"Test Cases: {results['aggregate']['num_test_cases']}")
    
    if results['aggregate']['evaluation_breakdown']:
        logger.info("\nBreakdown by evaluation type:")
        for eval_type, metrics in results['aggregate']['evaluation_breakdown'].items():
            logger.info(f"  {eval_type}: {metrics['avg_score']:.3f} (Pass rate: {metrics['pass_rate']:.1%})")
    
    return results


def demonstrate_mock_summarization():
    """Demonstrate summarization with mock responses when API key is not available."""
    logger.info("Running mock summarization demonstration...")
    
    documents = create_sample_documents()
    
    # Simple mock summarizer based on keywords
    def mock_summarizer(text, doc_type="general"):
        text_lower = text.lower()
        
        if doc_type == "sublease":
            return """
            <parties involved>
            - Sublessor: TechCorp Innovations, LLC
            - Sublessee: StartupVentures Inc.
            - Original Lessor: Metropolitan Properties Group
            </parties involved>
            
            <property details>
            - Address: 1500 Innovation Drive, Suite 200, San Francisco, CA
            - Description: 5,000 square feet of modern office space
            - Permitted Use: General office operations and software development
            </property details>
            
            <term and rent>
            - Start Date: February 1, 2024
            - End Date: January 31, 2027 (3 years)
            - Monthly Rent: $25,000 for Year 1, increasing 3% annually
            - Security Deposit: $50,000
            </term and rent>
            """
        else:
            return "Mock summary: This document contains key business terms, parties involved, and important conditions that should be reviewed carefully."
    
    # Demonstrate mock sublease summarization
    mock_summary = mock_summarizer(documents["sublease"], "sublease")
    logger.info("Mock Sublease Summary:")
    logger.info("-" * 50)
    logger.info(mock_summary)
    
    # Parse structured output
    sections = parse_xml_sections(mock_summary)
    if sections:
        logger.info("\nParsed Sections:")
        for section_name, items in sections.items():
            logger.info(f"\n{section_name.title()}:")
            for item in items:
                logger.info(f"  • {item}")
    
    return mock_summary


if __name__ == "__main__":
    print("=" * 70)
    print("Legal Document Summarization Demo")
    print("=" * 70)
    
    # Run demonstrations
    basic_result = demonstrate_basic_summarization()
    guided_result = demonstrate_guided_summarization()
    domain_result = demonstrate_domain_specific_summarization()
    meta_result = demonstrate_meta_summarization()
    rag_result = demonstrate_rag_summarization()
    eval_result = demonstrate_evaluation()
    
    # Summary
    print("\n" + "=" * 70)
    print("Demo Summary")
    print("=" * 70)
    
    completed_demos = sum([
        1 if basic_result else 0,
        1 if guided_result else 0,
        1 if domain_result else 0,
        1 if meta_result else 0,
        1 if rag_result else 0,
        1 if eval_result else 0
    ])
    
    print(f"Completed demonstrations: {completed_demos}/6")
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\nNote: Set ANTHROPIC_API_KEY environment variable to run live demonstrations.")
    else:
        print("\nAll demonstrations completed successfully!")
    
    print("=" * 70)