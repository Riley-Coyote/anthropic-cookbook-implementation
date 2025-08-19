"""
Comprehensive test suite for classification implementations.
"""

import pytest
import tempfile
import os
import pandas as pd
from unittest.mock import Mock, patch

from .classifier import SimpleClassifier, RAGClassifier, RAGChainOfThoughtClassifier
from .vector_db import VectorDB
from .evaluator import ClassificationEvaluator, load_data


class TestVectorDB:
    """Test vector database functionality."""
    
    def test_init_with_mock_embeddings(self):
        """Test VectorDB initialization with mock embeddings."""
        db = VectorDB()
        assert db.use_mock is True
        assert len(db.embeddings) == 0
        assert len(db.metadata) == 0
    
    def test_mock_embedding_generation(self):
        """Test mock embedding generation."""
        db = VectorDB()
        embedding = db._get_mock_embedding("test text")
        assert len(embedding) == 16
        assert all(isinstance(x, float) for x in embedding)
        assert all(-1.0 <= x <= 1.0 for x in embedding)
    
    def test_load_data(self):
        """Test loading data into vector database."""
        db = VectorDB()
        test_data = [
            {"text": "Hello world", "label": "Test"},
            {"text": "Another example", "label": "Example"}
        ]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db.db_path = os.path.join(tmpdir, "test_db.pkl")
            db.load_data(test_data)
            
            assert len(db.embeddings) == 2
            assert len(db.metadata) == 2
            assert db.metadata[0]["text"] == "Hello world"
            assert db.metadata[0]["label"] == "Test"
    
    def test_search(self):
        """Test semantic search functionality."""
        db = VectorDB()
        test_data = [
            {"text": "Hello world", "label": "Greeting"},
            {"text": "Goodbye world", "label": "Farewell"},
            {"text": "How are you?", "label": "Question"}
        ]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db.db_path = os.path.join(tmpdir, "test_db.pkl")
            db.load_data(test_data)
            
            results = db.search("Hello there", k=2)
            assert len(results) <= 2
            assert all("metadata" in result for result in results)
            assert all("similarity" in result for result in results)
    
    def test_save_and_load_db(self):
        """Test saving and loading database."""
        db = VectorDB()
        test_data = [{"text": "Test", "label": "Label"}]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db.db_path = os.path.join(tmpdir, "test_db.pkl")
            db.load_data(test_data)
            
            # Create new db instance and load
            db2 = VectorDB()
            db2.db_path = db.db_path
            db2.load_db()
            
            assert len(db2.embeddings) == len(db.embeddings)
            assert len(db2.metadata) == len(db.metadata)
            assert db2.metadata[0]["text"] == "Test"


class TestClassifiers:
    """Test classification implementations."""
    
    @pytest.fixture
    def mock_anthropic_client(self):
        """Mock Anthropic client for testing."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock(text="Billing Inquiries")]
        mock_client.messages.create.return_value = mock_response
        return mock_client
    
    @pytest.fixture
    def test_training_data(self):
        """Sample training data for testing."""
        return [
            {"text": "I need help with my bill", "label": "Billing Inquiries"},
            {"text": "How do I file a claim?", "label": "Claims Assistance"},
            {"text": "What is covered under my policy?", "label": "Coverage Explanations"}
        ]
    
    def test_simple_classifier_init(self):
        """Test SimpleClassifier initialization."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            classifier = SimpleClassifier()
            assert classifier.api_key == 'test_key'
            assert classifier.model == "claude-3-haiku-20240307"
    
    def test_simple_classifier_classify(self, mock_anthropic_client):
        """Test SimpleClassifier classification."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            classifier = SimpleClassifier()
            classifier.client = mock_anthropic_client
            
            result = classifier.classify("I have a billing question")
            assert result == "Billing Inquiries"
            mock_anthropic_client.messages.create.assert_called_once()
    
    def test_rag_classifier_init(self, test_training_data):
        """Test RAGClassifier initialization and training data loading."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            classifier = RAGClassifier()
            assert classifier.vector_db is not None
            
            with tempfile.TemporaryDirectory() as tmpdir:
                classifier.vector_db.db_path = os.path.join(tmpdir, "test_db.pkl")
                classifier.load_training_data(test_training_data)
                assert len(classifier.vector_db.metadata) == 3
    
    def test_rag_classifier_classify(self, mock_anthropic_client, test_training_data):
        """Test RAGClassifier classification."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            classifier = RAGClassifier()
            classifier.client = mock_anthropic_client
            
            with tempfile.TemporaryDirectory() as tmpdir:
                classifier.vector_db.db_path = os.path.join(tmpdir, "test_db.pkl")
                classifier.load_training_data(test_training_data)
                
                result = classifier.classify("I need help with billing")
                assert result == "Billing Inquiries"
    
    def test_rag_cot_classifier_classify(self, mock_anthropic_client, test_training_data):
        """Test RAGChainOfThoughtClassifier classification."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock response with Chain of Thought format
            mock_response = Mock()
            mock_response.content = [Mock(text="Analysis here<category>Billing Inquiries")]
            mock_anthropic_client.messages.create.return_value = mock_response
            
            classifier = RAGChainOfThoughtClassifier()
            classifier.client = mock_anthropic_client
            
            with tempfile.TemporaryDirectory() as tmpdir:
                classifier.vector_db.db_path = os.path.join(tmpdir, "test_db.pkl")
                classifier.load_training_data(test_training_data)
                
                result = classifier.classify("I need help with billing")
                assert result == "Billing Inquiries"
    
    def test_category_validation(self, mock_anthropic_client):
        """Test that classifiers handle invalid categories."""
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock response with invalid category
            mock_response = Mock()
            mock_response.content = [Mock(text="Invalid Category")]
            mock_anthropic_client.messages.create.return_value = mock_response
            
            classifier = SimpleClassifier()
            classifier.client = mock_anthropic_client
            
            result = classifier.classify("Test text")
            assert result == "General Inquiries"  # Should fallback to default


class TestEvaluator:
    """Test evaluation framework."""
    
    def test_evaluator_init(self):
        """Test evaluator initialization."""
        evaluator = ClassificationEvaluator(max_concurrent_requests=2)
        assert evaluator.max_concurrent_requests == 2
    
    def test_evaluate_basic(self):
        """Test basic evaluation functionality."""
        def mock_classifier(text):
            # Simple mock that returns first word as category
            if "billing" in text.lower():
                return "Billing Inquiries"
            elif "claim" in text.lower():
                return "Claims Assistance"
            else:
                return "General Inquiries"
        
        evaluator = ClassificationEvaluator()
        X = ["I have a billing question", "How do I file a claim?", "General question"]
        y_true = ["Billing Inquiries", "Claims Assistance", "General Inquiries"]
        
        results = evaluator.evaluate(X, y_true, mock_classifier)
        
        assert 'accuracy' in results
        assert 'f1_macro' in results
        assert 'f1_weighted' in results
        assert 'confusion_matrix' in results
        assert 'classification_report' in results
        assert results['accuracy'] == 1.0  # Perfect classification for this simple test
    
    def test_print_classification_report(self, capsys):
        """Test classification report printing."""
        def mock_classifier(text):
            return "Billing Inquiries"
        
        evaluator = ClassificationEvaluator()
        X = ["Test 1", "Test 2"]
        y_true = ["Billing Inquiries", "Claims Assistance"]
        
        results = evaluator.evaluate(X, y_true, mock_classifier)
        evaluator.print_classification_report(results)
        
        captured = capsys.readouterr()
        assert "Classification Report" in captured.out
        assert "Accuracy" in captured.out
    
    def test_analyze_errors(self):
        """Test error analysis functionality."""
        def mock_classifier(text):
            return "Billing Inquiries"  # Always returns same category
        
        evaluator = ClassificationEvaluator()
        X = ["Test 1", "Test 2", "Test 3"]
        y_true = ["Billing Inquiries", "Claims Assistance", "General Inquiries"]
        
        results = evaluator.evaluate(X, y_true, mock_classifier)
        error_df = evaluator.analyze_errors(results)
        
        assert len(error_df) == 2  # Two misclassifications
        assert 'text' in error_df.columns
        assert 'true_label' in error_df.columns
        assert 'predicted_label' in error_df.columns
    
    def test_compare_classifiers(self):
        """Test classifier comparison functionality."""
        def classifier_1(text):
            return "Billing Inquiries"
        
        def classifier_2(text):
            if "billing" in text.lower():
                return "Billing Inquiries"
            return "General Inquiries"
        
        evaluator = ClassificationEvaluator()
        X = ["I have a billing question", "General question"]
        y_true = ["Billing Inquiries", "General Inquiries"]
        
        classifiers = {
            "Always Billing": classifier_1,
            "Smart Classifier": classifier_2
        }
        
        comparison_df = evaluator.compare_classifiers(X, y_true, classifiers)
        
        assert len(comparison_df) == 2
        assert 'Classifier' in comparison_df.columns
        assert 'Accuracy' in comparison_df.columns
        assert comparison_df.iloc[0]['Accuracy'] >= comparison_df.iloc[1]['Accuracy']  # Sorted by accuracy


class TestDataLoading:
    """Test data loading utilities."""
    
    def test_load_data(self):
        """Test loading data from TSV files."""
        # Create temporary TSV files
        train_data = pd.DataFrame({
            'text': ['Train text 1', 'Train text 2'],
            'label': ['Label 1', 'Label 2']
        })
        
        test_data = pd.DataFrame({
            'text': ['Test text 1', 'Test text 2'],
            'label': ['Label 1', 'Label 2']
        })
        
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = os.path.join(tmpdir, "train.tsv")
            test_path = os.path.join(tmpdir, "test.tsv")
            
            train_data.to_csv(train_path, sep='\t', index=False)
            test_data.to_csv(test_path, sep='\t', index=False)
            
            training_data, test_texts, test_labels = load_data(train_path, test_path)
            
            assert len(training_data) == 2
            assert len(test_texts) == 2
            assert len(test_labels) == 2
            assert training_data[0]['text'] == 'Train text 1'
            assert training_data[0]['label'] == 'Label 1'
            assert test_texts[0] == 'Test text 1'
            assert test_labels[0] == 'Label 1'


class TestIntegration:
    """Integration tests for the complete classification pipeline."""
    
    def test_end_to_end_classification_pipeline(self):
        """Test complete classification pipeline."""
        # Sample data
        training_data = [
            {"text": "I have a question about my monthly premium charges", "label": "Billing Inquiries"},
            {"text": "How do I submit documentation for my claim?", "label": "Claims Assistance"},
            {"text": "What types of damage are covered under my policy?", "label": "Coverage Explanations"},
            {"text": "I want to add collision coverage to my auto policy", "label": "Policy Administration"},
            {"text": "Can you help me get a quote for home insurance?", "label": "Quotes and Proposals"}
        ]
        
        test_texts = [
            "I need help understanding my bill",
            "How do I file a claim for water damage?",
            "What is my deductible for windshield replacement?"
        ]
        
        test_labels = [
            "Billing Inquiries",
            "Claims Assistance", 
            "Coverage Explanations"
        ]
        
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test_key'}):
            # Mock anthropic responses
            with patch('anthropic.Anthropic') as mock_anthropic:
                mock_client = Mock()
                mock_responses = [
                    Mock(content=[Mock(text="Billing Inquiries")]),
                    Mock(content=[Mock(text="Claims Assistance")]),
                    Mock(content=[Mock(text="Coverage Explanations")])
                ]
                mock_client.messages.create.side_effect = mock_responses
                mock_anthropic.return_value = mock_client
                
                # Test simple classifier
                classifier = SimpleClassifier()
                evaluator = ClassificationEvaluator()
                
                results = evaluator.evaluate(test_texts, test_labels, classifier.classify)
                
                assert results['accuracy'] == 1.0
                assert len(results['y_pred']) == 3
                assert len(results['y_true']) == 3


if __name__ == "__main__":
    pytest.main([__file__])