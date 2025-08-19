#!/usr/bin/env python3
"""
Test suite for JSON Mode Implementation
"""

import pytest
import json
import sys
import os
from unittest.mock import Mock, patch, MagicMock
from pydantic import BaseModel
from typing import List, Optional

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from json_mode import (
    JSONExtractor,
    ClaudeJSONMode,
    JSONExtractionMethod,
    JSONExtractionResult,
    Athlete,
    AthleteList,
    Product
)


class TestJSONExtractor:
    """Test suite for JSONExtractor class"""
    
    def test_extract_basic_object(self):
        """Test basic extraction of JSON object"""
        text = 'Here is some JSON: {"name": "John", "age": 30}'
        result = JSONExtractor.extract_basic(text)
        assert result == {"name": "John", "age": 30}
    
    def test_extract_basic_array(self):
        """Test basic extraction of JSON array"""
        text = 'Data: [1, 2, 3, 4, 5]'
        result = JSONExtractor.extract_basic(text)
        assert result == [1, 2, 3, 4, 5]
    
    def test_extract_basic_with_text_before_and_after(self):
        """Test extraction with surrounding text"""
        text = 'The result is {"status": "success", "value": 42} as expected.'
        result = JSONExtractor.extract_basic(text)
        assert result == {"status": "success", "value": 42}
    
    def test_extract_basic_nested(self):
        """Test extraction of nested JSON"""
        text = '{"outer": {"inner": {"value": "nested"}}}'
        result = JSONExtractor.extract_basic(text)
        assert result == {"outer": {"inner": {"value": "nested"}}}
    
    def test_extract_basic_no_json(self):
        """Test extraction when no JSON present"""
        text = "This text contains no JSON at all"
        result = JSONExtractor.extract_basic(text)
        assert result is None
    
    def test_extract_basic_invalid_json(self):
        """Test extraction with invalid JSON"""
        text = '{"invalid": json without quotes}'
        result = JSONExtractor.extract_basic(text)
        assert result is None
    
    def test_extract_from_code_block_json(self):
        """Test extraction from json code block"""
        text = '''
        Here is the data:
        ```json
        {"name": "Alice", "score": 95}
        ```
        '''
        result = JSONExtractor.extract_from_code_block(text)
        assert result == {"name": "Alice", "score": 95}
    
    def test_extract_from_code_block_plain(self):
        """Test extraction from plain code block"""
        text = '''
        ```
        [1, 2, 3]
        ```
        '''
        result = JSONExtractor.extract_from_code_block(text)
        assert result == [1, 2, 3]
    
    def test_extract_from_code_block_multiple(self):
        """Test extraction with multiple code blocks"""
        text = '''
        First block:
        ```json
        {"first": true}
        ```
        
        Second block:
        ```json
        {"second": true}
        ```
        '''
        result = JSONExtractor.extract_from_code_block(text)
        assert result == {"first": True}  # Returns first valid JSON
    
    def test_extract_from_xml_tags(self):
        """Test extraction from XML tags"""
        text = '''
        <data>{"key": "value1"}</data>
        Some text
        <data>{"key": "value2"}</data>
        '''
        results = JSONExtractor.extract_from_xml_tags(text, "data")
        assert len(results) == 2
        assert results[0] == {"key": "value1"}
        assert results[1] == {"key": "value2"}
    
    def test_extract_from_xml_tags_nested(self):
        """Test extraction from XML tags with nested JSON"""
        text = '<result>{"data": {"nested": [1, 2, 3]}}</result>'
        results = JSONExtractor.extract_from_xml_tags(text, "result")
        assert len(results) == 1
        assert results[0] == {"data": {"nested": [1, 2, 3]}}
    
    def test_extract_from_xml_tags_no_match(self):
        """Test extraction when tag not found"""
        text = '<other>{"key": "value"}</other>'
        results = JSONExtractor.extract_from_xml_tags(text, "data")
        assert results == []
    
    def test_extract_smart_code_block(self):
        """Test smart extraction preferring code blocks"""
        text = '''
        JSON data: {"not": "this"}
        
        ```json
        {"prefer": "this"}
        ```
        '''
        result = JSONExtractor.extract_smart(text)
        assert result == {"prefer": "this"}
    
    def test_extract_smart_basic_fallback(self):
        """Test smart extraction falling back to basic"""
        text = 'Result: {"fallback": "basic"}'
        result = JSONExtractor.extract_smart(text)
        assert result == {"fallback": "basic"}
    
    def test_extract_smart_xml_fallback(self):
        """Test smart extraction falling back to XML tags"""
        text = '<json>{"from": "xml"}</json>'
        result = JSONExtractor.extract_smart(text)
        assert result == {"from": "xml"}
    
    def test_extract_smart_no_json(self):
        """Test smart extraction with no JSON"""
        text = "No JSON here at all"
        result = JSONExtractor.extract_smart(text)
        assert result is None


class TestJSONExtractionResult:
    """Test suite for JSONExtractionResult class"""
    
    def test_successful_result(self):
        """Test successful extraction result"""
        result = JSONExtractionResult(
            success=True,
            data={"test": "data"},
            raw_response="raw text",
            method_used=JSONExtractionMethod.BASIC
        )
        
        assert result.success is True
        assert result.data == {"test": "data"}
        assert result.error is None
        assert result.method_used == JSONExtractionMethod.BASIC
    
    def test_failed_result(self):
        """Test failed extraction result"""
        result = JSONExtractionResult(
            success=False,
            error="Extraction failed",
            method_used=JSONExtractionMethod.SMART
        )
        
        assert result.success is False
        assert result.data is None
        assert result.error == "Extraction failed"
    
    def test_to_dict(self):
        """Test conversion to dictionary"""
        result = JSONExtractionResult(
            success=True,
            data={"key": "value"},
            raw_response="response",
            method_used=JSONExtractionMethod.PREFILLED
        )
        
        result_dict = result.to_dict()
        assert result_dict["success"] is True
        assert result_dict["data"] == {"key": "value"}
        assert result_dict["method_used"] == JSONExtractionMethod.PREFILLED


class TestClaudeJSONMode:
    """Test suite for ClaudeJSONMode class"""
    
    def test_initialization_without_api_key(self):
        """Test initialization without API key raises error"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="API key not provided"):
                ClaudeJSONMode(api_key=None)
    
    @patch('json_mode.Anthropic')
    def test_initialization_with_api_key(self, mock_anthropic):
        """Test successful initialization"""
        json_mode = ClaudeJSONMode(api_key="test_key")
        assert json_mode.api_key == "test_key"
        assert json_mode.default_method == JSONExtractionMethod.SMART
    
    @patch('json_mode.Anthropic')
    def test_get_json_basic_method(self, mock_anthropic):
        """Test get_json with basic method"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='Result: {"key": "value"}')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get me JSON",
            method=JSONExtractionMethod.BASIC
        )
        
        assert result.success is True
        assert result.data == {"key": "value"}
        assert result.method_used == JSONExtractionMethod.BASIC
    
    @patch('json_mode.Anthropic')
    def test_get_json_prefilled_method(self, mock_anthropic):
        """Test get_json with prefilled method"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='"key": "value"}')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get me JSON",
            method=JSONExtractionMethod.PREFILLED
        )
        
        assert result.success is True
        assert result.data == {"key": "value"}
        assert result.method_used == JSONExtractionMethod.PREFILLED
    
    @patch('json_mode.Anthropic')
    def test_get_json_xml_method(self, mock_anthropic):
        """Test get_json with XML tags method"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='<json>{"xml": "data"}</json>')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get me JSON",
            method=JSONExtractionMethod.XML_TAGS
        )
        
        assert result.success is True
        assert result.data == {"xml": "data"}
        assert result.method_used == JSONExtractionMethod.XML_TAGS
    
    @patch('json_mode.Anthropic')
    def test_get_json_code_block_method(self, mock_anthropic):
        """Test get_json with code block method"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='```json\n{"code": "block"}\n```')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get me JSON",
            method=JSONExtractionMethod.CODE_BLOCK
        )
        
        assert result.success is True
        assert result.data == {"code": "block"}
        assert result.method_used == JSONExtractionMethod.CODE_BLOCK
    
    @patch('json_mode.Anthropic')
    def test_get_json_with_schema_validation(self, mock_anthropic):
        """Test get_json with Pydantic schema validation"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='{"name": "MacBook", "price": 1299.99, "category": "Electronics", "in_stock": true}')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get product JSON",
            schema=Product,
            method=JSONExtractionMethod.BASIC
        )
        
        assert result.success is True
        assert result.data["name"] == "MacBook"
        assert result.data["price"] == 1299.99
        assert result.data["in_stock"] is True
    
    @patch('json_mode.Anthropic')
    def test_get_json_with_invalid_schema(self, mock_anthropic):
        """Test get_json with schema validation failure"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='{"name": "Invalid", "price": "not_a_number"}')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get product JSON",
            schema=Product,
            method=JSONExtractionMethod.BASIC
        )
        
        assert result.success is False
        assert "Validation error" in result.error
    
    @patch('json_mode.Anthropic')
    def test_get_json_with_examples(self, mock_anthropic):
        """Test get_json with examples"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='{"similar": "to_example"}')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        examples = [{"example": "data"}]
        result = json_mode.get_json(
            "Get JSON like examples",
            examples=examples,
            method=JSONExtractionMethod.BASIC
        )
        
        assert result.success is True
        assert mock_client.messages.create.called
        # Check that examples were included in prompt
        call_args = mock_client.messages.create.call_args
        assert "Examples:" in call_args[1]["messages"][0]["content"]
    
    @patch('json_mode.Anthropic')
    def test_batch_get_json(self, mock_anthropic):
        """Test batch JSON extraction"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text='{"batch": "result"}')]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
        results = json_mode.batch_get_json(prompts)
        
        assert len(results) == 3
        assert all(r.success for r in results)
        assert mock_client.messages.create.call_count == 3
    
    @patch('json_mode.Anthropic')
    def test_error_handling(self, mock_anthropic):
        """Test error handling in get_json"""
        # Setup mock to raise exception
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.side_effect = Exception("API Error")
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json("Get JSON")
        
        assert result.success is False
        assert "API Error" in result.error
    
    @patch('json_mode.Anthropic')
    def test_no_json_found(self, mock_anthropic):
        """Test handling when no JSON is found"""
        # Setup mock
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        
        mock_response = Mock()
        mock_response.content = [Mock(text="No JSON here at all")]
        mock_client.messages.create.return_value = mock_response
        
        # Test
        json_mode = ClaudeJSONMode(api_key="test_key")
        result = json_mode.get_json(
            "Get JSON",
            method=JSONExtractionMethod.BASIC
        )
        
        assert result.success is False
        assert "No valid JSON found" in result.error


class TestPydanticModels:
    """Test suite for Pydantic models"""
    
    def test_athlete_model(self):
        """Test Athlete model"""
        athlete = Athlete(
            name="Usain Bolt",
            sport="Track and Field",
            country="Jamaica",
            medals=8
        )
        
        assert athlete.name == "Usain Bolt"
        assert athlete.sport == "Track and Field"
        assert athlete.country == "Jamaica"
        assert athlete.medals == 8
    
    def test_athlete_model_minimal(self):
        """Test Athlete model with minimal fields"""
        athlete = Athlete(
            name="John Doe",
            sport="Swimming"
        )
        
        assert athlete.name == "John Doe"
        assert athlete.sport == "Swimming"
        assert athlete.country is None
        assert athlete.medals is None
    
    def test_athlete_list_model(self):
        """Test AthleteList model"""
        athletes = AthleteList(
            athletes=[
                Athlete(name="Athlete 1", sport="Sport 1"),
                Athlete(name="Athlete 2", sport="Sport 2")
            ]
        )
        
        assert len(athletes.athletes) == 2
        assert athletes.athletes[0].name == "Athlete 1"
    
    def test_product_model(self):
        """Test Product model"""
        product = Product(
            name="Laptop",
            price=999.99,
            category="Electronics",
            in_stock=True,
            description="High-performance laptop"
        )
        
        assert product.name == "Laptop"
        assert product.price == 999.99
        assert product.category == "Electronics"
        assert product.in_stock is True
        assert product.description == "High-performance laptop"


def test_extraction_methods_enum():
    """Test JSONExtractionMethod enum values"""
    assert JSONExtractionMethod.BASIC.value == "basic"
    assert JSONExtractionMethod.PREFILLED.value == "prefilled"
    assert JSONExtractionMethod.XML_TAGS.value == "xml_tags"
    assert JSONExtractionMethod.CODE_BLOCK.value == "code_block"
    assert JSONExtractionMethod.SMART.value == "smart"


@pytest.fixture
def json_mode():
    """Fixture for ClaudeJSONMode with mocked client"""
    with patch('json_mode.Anthropic'):
        return ClaudeJSONMode(api_key="test_key")


def test_integration_flow(json_mode):
    """Integration test for complete JSON extraction flow"""
    with patch.object(json_mode.client.messages, 'create') as mock_create:
        # Setup mock response
        mock_response = Mock()
        mock_response.content = [Mock(text='{"integrated": "test"}')]
        mock_create.return_value = mock_response
        
        # Test different methods
        methods = [
            JSONExtractionMethod.BASIC,
            JSONExtractionMethod.PREFILLED,
            JSONExtractionMethod.XML_TAGS,
            JSONExtractionMethod.CODE_BLOCK,
            JSONExtractionMethod.SMART
        ]
        
        for method in methods:
            # Adjust mock response for each method
            if method == JSONExtractionMethod.PREFILLED:
                mock_response.content = [Mock(text='"integrated": "test"}')]
            elif method == JSONExtractionMethod.XML_TAGS:
                mock_response.content = [Mock(text='<json>{"integrated": "test"}</json>')]
            elif method == JSONExtractionMethod.CODE_BLOCK:
                mock_response.content = [Mock(text='```json\n{"integrated": "test"}\n```')]
            else:
                mock_response.content = [Mock(text='{"integrated": "test"}')]
            
            result = json_mode.get_json("Test prompt", method=method)
            assert result.method_used == method


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])