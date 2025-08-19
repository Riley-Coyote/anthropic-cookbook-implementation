"""
Integration tests for LlamaIndex Anthropic components.

This module provides comprehensive integration tests that verify
all components work together correctly.
"""

import os
import pytest
import tempfile
from pathlib import Path

from ..core.config import LlamaIndexConfig, get_default_config
from ..core.anthropic_integration import AnthropicLLMIntegration
from ..basic_rag import BasicRAGWithLlamaIndex
from ..react_agent import ReActAgent, ReActAgentDemo
from ..evaluation import ComprehensiveEvaluator, EvaluationSuite, TestCase
from ..mock.mock_documents import MockDocument


class TestCoreIntegration:
    """Test core integration functionality."""
    
    def test_config_creation(self):
        """Test configuration creation and validation."""
        config = get_default_config("development")
        assert config.use_mock == True
        assert config.model_name == "claude-3-opus-20240229"
        
        # Test production config
        config_prod = get_default_config("production")
        assert config_prod.use_mock == False
        assert config_prod.verbose == False
    
    def test_anthropic_integration_mock(self):
        """Test Anthropic integration with mock components."""
        config = LlamaIndexConfig(use_mock=True)
        integration = AnthropicLLMIntegration(config)
        
        # Test validation
        validation = integration.validate_setup()
        assert validation['overall_status'] == True
        assert validation['llm_available'] == True
        assert validation['embed_model_available'] == True
        
        # Test completion
        response = integration.complete("Hello, world!")
        assert isinstance(response, str)
        assert len(response) > 0
        
        # Test embedding
        embedding = integration.embed_text("Test text")
        assert isinstance(embedding, list)
        assert len(embedding) == 768  # Default embedding dimension
        
        # Test usage stats
        stats = integration.get_usage_stats()
        assert stats['total_requests'] >= 1
        assert stats['error_count'] == 0
    
    def test_model_info(self):
        """Test model information retrieval."""
        config = LlamaIndexConfig(use_mock=True)
        integration = AnthropicLLMIntegration(config)
        
        info = integration.get_model_info()
        assert info['llm_model'] == "claude-3-opus-20240229"
        assert info['use_mock'] == True
        assert info['temperature'] == 0.0


class TestBasicRAG:
    """Test basic RAG functionality."""
    
    def test_rag_setup(self):
        """Test RAG system setup."""
        rag = BasicRAGWithLlamaIndex(use_mock=True)
        rag.setup_pipeline()
        
        assert rag.index is not None
        assert rag.query_engine is not None
    
    def test_rag_query(self):
        """Test RAG querying."""
        rag = BasicRAGWithLlamaIndex(use_mock=True)
        rag.setup_pipeline()
        
        response = rag.query("What did the author do growing up?")
        assert isinstance(response, str)
        assert len(response) > 0
    
    def test_rag_with_custom_documents(self):
        """Test RAG with custom documents."""
        # Create custom documents
        docs = [
            MockDocument("This is a test document about AI.", {"topic": "AI"}),
            MockDocument("This document discusses machine learning.", {"topic": "ML"}),
            MockDocument("Deep learning is a subset of machine learning.", {"topic": "DL"})
        ]
        
        rag = BasicRAGWithLlamaIndex(use_mock=True)
        rag.setup_pipeline(documents=docs)
        
        response = rag.query("What is machine learning?")
        assert isinstance(response, str)
        assert len(response) > 0
    
    def test_rag_statistics(self):
        """Test RAG statistics tracking."""
        rag = BasicRAGWithLlamaIndex(use_mock=True)
        rag.setup_pipeline()
        
        # Make some queries
        rag.query("Test query 1")
        rag.query("Test query 2")
        
        stats = rag.get_stats()
        assert stats['total_queries'] == 2
        assert stats['total_execution_time'] > 0


class TestReActAgent:
    """Test ReAct agent functionality."""
    
    def test_agent_setup(self):
        """Test agent setup with tools."""
        demo = ReActAgentDemo(use_mock=True)
        tools = demo.create_calculator_tools()
        
        agent = ReActAgent.from_tools(tools, verbose=False)
        assert len(agent.tools) == len(tools)
        assert agent.llm is not None
    
    def test_calculator_agent(self):
        """Test agent with calculator tools."""
        demo = ReActAgentDemo(use_mock=True)
        tools = demo.create_calculator_tools()
        
        agent = ReActAgent.from_tools(tools, verbose=False)
        
        # Test simple calculation
        response = agent.chat("What is 2 + 3?")
        assert isinstance(response.response, str)
        assert len(response.response) > 0
    
    def test_rag_agent(self):
        """Test agent with RAG tools."""
        demo = ReActAgentDemo(use_mock=True)
        tools = demo.create_rag_tools()
        
        agent = ReActAgent.from_tools(tools, verbose=False)
        
        # Test RAG query
        response = agent.chat("What was Lyft's revenue in 2021?")
        assert isinstance(response.response, str)
        assert len(response.response) > 0
    
    def test_agent_prompts(self):
        """Test agent prompt inspection."""
        demo = ReActAgentDemo(use_mock=True)
        tools = demo.create_calculator_tools()
        
        agent = ReActAgent.from_tools(tools, verbose=False)
        prompts = agent.get_prompts()
        
        assert 'agent_worker:system_prompt' in prompts
        assert hasattr(prompts['agent_worker:system_prompt'], 'template')


class TestEvaluation:
    """Test evaluation framework."""
    
    def test_evaluator_setup(self):
        """Test evaluator setup."""
        config = LlamaIndexConfig(use_mock=True)
        evaluator = ComprehensiveEvaluator(config)
        
        assert len(evaluator.evaluators) >= 3  # relevance, faithfulness, context_precision
        assert 'relevance' in evaluator.evaluators
        assert 'faithfulness' in evaluator.evaluators
        assert 'context_precision' in evaluator.evaluators
    
    def test_single_evaluation(self):
        """Test single evaluation."""
        config = LlamaIndexConfig(use_mock=True)
        evaluator = ComprehensiveEvaluator(config)
        
        results = evaluator.evaluate_single(
            query="What is AI?",
            response="AI is artificial intelligence.",
            context=["Artificial intelligence (AI) is machine intelligence."]
        )
        
        assert len(results) >= 3
        for result in results:
            assert hasattr(result, 'metric_name')
            assert hasattr(result, 'score')
            assert 0.0 <= result.score <= 1.0
    
    def test_evaluation_suite(self):
        """Test evaluation suite creation and loading."""
        config = LlamaIndexConfig(use_mock=True)
        evaluator = ComprehensiveEvaluator(config)
        
        # Create test suite
        suite = evaluator.create_rag_test_suite()
        assert len(suite.test_cases) > 0
        assert suite.name == "RAG System Evaluation"
        
        # Test suite save/load
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            suite.save(f.name)
            
            loaded_suite = EvaluationSuite.load(f.name)
            assert loaded_suite.name == suite.name
            assert len(loaded_suite.test_cases) == len(suite.test_cases)
            
            # Cleanup
            os.unlink(f.name)
    
    def test_batch_evaluation(self):
        """Test batch evaluation."""
        config = LlamaIndexConfig(use_mock=True)
        evaluator = ComprehensiveEvaluator(config)
        
        # Create test cases
        test_cases = [
            TestCase(query="What is AI?", context=["AI is artificial intelligence."]),
            TestCase(query="What is ML?", context=["ML is machine learning."])
        ]
        
        # Simple query system
        def simple_system(query: str) -> str:
            return f"Answer to: {query}"
        
        results = evaluator.evaluate_batch(test_cases, simple_system)
        assert len(results) == 2
        assert all(len(result_set) >= 3 for result_set in results)


class TestDocuments:
    """Test document handling."""
    
    def test_mock_document_creation(self):
        """Test mock document creation."""
        doc = MockDocument("Test content", {"source": "test"})
        assert doc.text == "Test content"
        assert doc.metadata["source"] == "test"
        assert doc.id_ is not None
    
    def test_document_directory_reader(self):
        """Test directory reader."""
        from ..mock.mock_documents import MockSimpleDirectoryReader
        
        # Test with non-existent directory (should create samples)
        reader = MockSimpleDirectoryReader(input_dir="/nonexistent")
        docs = reader.load_data()
        
        assert len(docs) > 0
        assert all(isinstance(doc, MockDocument) for doc in docs)
    
    def test_document_file_reader(self):
        """Test file reader."""
        from ..mock.mock_documents import MockSimpleDirectoryReader
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("This is test content for the document.")
            temp_path = f.name
        
        try:
            reader = MockSimpleDirectoryReader(input_files=[temp_path])
            docs = reader.load_data()
            
            assert len(docs) == 1
            assert "test content" in docs[0].text
            
        finally:
            os.unlink(temp_path)


class TestMultiModal:
    """Test multi-modal functionality."""
    
    def test_image_document_creation(self):
        """Test image document creation."""
        from ..mock.mock_multimodal import MockImageDocument
        
        img_doc = MockImageDocument()
        assert img_doc.image_data is not None
        assert len(img_doc.get_base64()) > 0
    
    def test_multimodal_llm(self):
        """Test multi-modal LLM."""
        from ..mock.mock_multimodal import MockAnthropicMultiModal, MockImageDocument
        
        llm = MockAnthropicMultiModal()
        img_doc = MockImageDocument()
        
        response = llm.complete("Describe this image", [img_doc])
        assert isinstance(response.text, str)
        assert len(response.text) > 0


class TestEndToEnd:
    """End-to-end integration tests."""
    
    def test_complete_rag_workflow(self):
        """Test complete RAG workflow from setup to evaluation."""
        # Setup RAG system
        rag = BasicRAGWithLlamaIndex(use_mock=True)
        rag.setup_pipeline()
        
        # Test query
        response = rag.query("What did the author do growing up?")
        assert isinstance(response, str)
        
        # Evaluate response
        config = LlamaIndexConfig(use_mock=True)
        evaluator = ComprehensiveEvaluator(config)
        
        results = evaluator.evaluate_single(
            query="What did the author do growing up?",
            response=response,
            context=["Author worked on writing and programming."]
        )
        
        assert len(results) >= 3
        assert all(0.0 <= r.score <= 1.0 for r in results)
    
    def test_agent_rag_integration(self):
        """Test agent with RAG tools integration."""
        # Create RAG-enabled agent
        demo = ReActAgentDemo(use_mock=True)
        tools = demo.create_rag_tools()
        
        agent = ReActAgent.from_tools(tools, verbose=False)
        
        # Test complex query requiring tool use
        response = agent.chat("Compare Uber and Lyft's 2021 performance")
        assert isinstance(response.response, str)
        assert len(response.response) > 0


def run_all_tests():
    """Run all integration tests."""
    print("Running LlamaIndex Anthropic Integration Tests...")
    
    # Run pytest programmatically
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_all_tests()