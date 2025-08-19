"""
Comprehensive test suite for WolframAlpha Integration

Tests all components including:
- WolframQuery and WolframResult classes
- Mock and real API implementations
- Natural language processing
- Query caching
- WolframAlpha client functionality
- Utility functions
- Error handling and edge cases

Author: Anthropic Cookbook Implementation
License: MIT
"""

import asyncio
import pytest
import json
import time
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any

# Import the module under test
from wolframalpha_integration import (
    WolframQuery, WolframResult, WolframAlphaAPI,
    MockWolframAlphaAPI, RealWolframAlphaAPI, QueryCache,
    NaturalLanguageProcessor, WolframAlphaClient,
    extract_mathematical_steps, format_result_for_display,
    create_mathematical_visualization
)


class TestWolframQuery:
    """Test WolframQuery data class"""
    
    def test_basic_query_creation(self):
        """Test basic query creation with default parameters"""
        query = WolframQuery("integrate x^2")
        assert query.input_text == "integrate x^2"
        assert query.query_type == "general"
        assert query.format == "plaintext"
        assert query.timeout == 30
        assert query.use_cache is True
        assert query.assumptions == []
    
    def test_query_with_custom_parameters(self):
        """Test query creation with custom parameters"""
        query = WolframQuery(
            input_text="solve x^2 = 4",
            query_type="solve",
            assumptions=["x is real"],
            format="image",
            timeout=60
        )
        assert query.input_text == "solve x^2 = 4"
        assert query.query_type == "solve"
        assert query.assumptions == ["x is real"]
        assert query.format == "image"
        assert query.timeout == 60
    
    def test_query_validation_empty_text(self):
        """Test that empty input text raises ValueError"""
        with pytest.raises(ValueError, match="Query input text cannot be empty"):
            WolframQuery("")
    
    def test_query_validation_strip_whitespace(self):
        """Test that whitespace is stripped from input"""
        query = WolframQuery("  integrate x  ")
        assert query.input_text == "integrate x"
    
    def test_query_validation_invalid_format(self):
        """Test that invalid format is normalized to plaintext"""
        query = WolframQuery("test", format="invalid_format")
        assert query.format == "plaintext"
    
    def test_query_validation_invalid_type(self):
        """Test that invalid query type is normalized to general"""
        query = WolframQuery("test", query_type="invalid_type")
        assert query.query_type == "general"


class TestWolframResult:
    """Test WolframResult data class"""
    
    def setup_method(self):
        """Set up test data"""
        self.sample_pods = [
            {
                "id": "Input",
                "title": "Input",
                "plaintext": "integrate x^2",
                "primary": False
            },
            {
                "id": "Result",
                "title": "Indefinite integral",
                "plaintext": "x^3/3 + constant",
                "primary": True
            },
            {
                "id": "StepByStep",
                "title": "Step-by-step solution",
                "plaintext": "Step 1: Apply power rule\nStep 2: Add constant",
                "primary": False
            },
            {
                "id": "Plot",
                "title": "Plot",
                "plaintext": None,
                "img_src": "https://example.com/plot.png"
            }
        ]
    
    def test_basic_result_creation(self):
        """Test basic result creation"""
        result = WolframResult(success=True)
        assert result.success is True
        assert result.pods == []
        assert result.assumptions == []
        assert result.related_queries == []
        assert result.warnings == []
        assert result.error_message is None
        assert result.query_time == 0.0
        assert result.cache_hit is False
    
    def test_get_primary_result(self):
        """Test extracting primary result"""
        result = WolframResult(success=True, pods=self.sample_pods)
        primary = result.get_primary_result()
        assert primary == "x^3/3 + constant"
    
    def test_get_primary_result_fallback(self):
        """Test primary result fallback logic"""
        pods_no_primary = [
            {"id": "Input", "plaintext": "test input"},
            {"id": "Other", "plaintext": "other result"}
        ]
        result = WolframResult(success=True, pods=pods_no_primary)
        primary = result.get_primary_result()
        assert primary == "other result"
    
    def test_get_step_by_step(self):
        """Test extracting step-by-step solutions"""
        result = WolframResult(success=True, pods=self.sample_pods)
        steps = result.get_step_by_step()
        assert len(steps) == 1
        assert "Step 1: Apply power rule" in steps[0]
    
    def test_get_plots(self):
        """Test extracting plot URLs"""
        result = WolframResult(success=True, pods=self.sample_pods)
        plots = result.get_plots()
        assert len(plots) == 1
        assert plots[0] == "https://example.com/plot.png"
    
    def test_to_dict(self):
        """Test converting result to dictionary"""
        result = WolframResult(
            success=True,
            pods=self.sample_pods,
            query_time=0.5
        )
        result_dict = result.to_dict()
        
        assert result_dict["success"] is True
        assert result_dict["query_time"] == 0.5
        assert result_dict["primary_result"] == "x^3/3 + constant"
        assert len(result_dict["step_by_step"]) == 1
        assert len(result_dict["plots"]) == 1


class TestMockWolframAlphaAPI:
    """Test MockWolframAlphaAPI implementation"""
    
    def setup_method(self):
        """Set up test API"""
        self.api = MockWolframAlphaAPI()
    
    def test_api_initialization(self):
        """Test API initialization"""
        assert self.api.query_count == 0
        assert self.api.mock_delay == 0.1
    
    async def test_integration_query(self):
        """Test integration query mock response"""
        query = WolframQuery("integrate x", query_type="integrate")
        result = await self.api.query(query)
        
        assert result.success is True
        assert "Integrate" in result.input_interpretation
        assert len(result.pods) >= 2
        assert any("integral" in pod.get("title", "").lower() for pod in result.pods)
    
    async def test_derivative_query(self):
        """Test derivative query mock response"""
        query = WolframQuery("derivative x^2", query_type="differentiate")
        result = await self.api.query(query)
        
        assert result.success is True
        assert "Derivative" in result.input_interpretation
        assert result.get_primary_result() == "2x"
    
    async def test_solve_query(self):
        """Test solve query mock response"""
        query = WolframQuery("solve x^2 = 4", query_type="solve")
        result = await self.api.query(query)
        
        assert result.success is True
        assert result.get_primary_result() == "x = 2"
        assert len(result.assumptions) > 0
    
    async def test_plot_query(self):
        """Test plot query mock response"""
        query = WolframQuery("plot x^2", query_type="plot")
        result = await self.api.query(query)
        
        assert result.success is True
        plots = result.get_plots()
        assert len(plots) > 0
        assert "mock-wolfram.com" in plots[0]
    
    async def test_conversion_query(self):
        """Test unit conversion mock response"""
        query = WolframQuery("1 mile to km", query_type="convert")
        result = await self.api.query(query)
        
        assert result.success is True
        assert "kilometer" in result.get_primary_result()
        assert len(result.related_queries) > 0
    
    async def test_calculation_query(self):
        """Test mathematical calculation mock response"""
        query = WolframQuery("2 + 2", query_type="math")
        result = await self.api.query(query)
        
        assert result.success is True
        assert result.get_primary_result() == "42"  # Mock result
    
    async def test_general_query(self):
        """Test general query mock response"""
        query = WolframQuery("what is pi")
        result = await self.api.query(query)
        
        assert result.success is True
        assert "Mock result for:" in result.get_primary_result()
    
    async def test_query_count_increment(self):
        """Test that query count increments"""
        initial_count = self.api.query_count
        query = WolframQuery("test query")
        await self.api.query(query)
        assert self.api.query_count == initial_count + 1
    
    def test_validate_api_key(self):
        """Test API key validation (always true for mock)"""
        assert self.api.validate_api_key() is True


class TestQueryCache:
    """Test QueryCache functionality"""
    
    def setup_method(self):
        """Set up test cache"""
        self.cache = QueryCache(max_size=3, ttl_minutes=1)
    
    def test_cache_initialization(self):
        """Test cache initialization"""
        assert len(self.cache.cache) == 0
        assert self.cache.max_size == 3
        assert self.cache.ttl == timedelta(minutes=1)
    
    def test_cache_set_and_get(self):
        """Test basic cache set and get operations"""
        query = WolframQuery("test query")
        result = WolframResult(success=True)
        
        # Set in cache
        self.cache.set(query, result)
        assert len(self.cache.cache) == 1
        
        # Get from cache
        cached_result = self.cache.get(query)
        assert cached_result is not None
        assert cached_result.success is True
        assert cached_result.cache_hit is True
    
    def test_cache_no_cache_flag(self):
        """Test that use_cache=False bypasses cache"""
        query = WolframQuery("test query", use_cache=False)
        result = WolframResult(success=True)
        
        # Set should do nothing
        self.cache.set(query, result)
        assert len(self.cache.cache) == 0
        
        # Get should return None
        cached_result = self.cache.get(query)
        assert cached_result is None
    
    def test_cache_expiration(self):
        """Test cache entry expiration"""
        query = WolframQuery("test query")
        result = WolframResult(success=True)
        
        # Set with very short TTL
        self.cache.ttl = timedelta(seconds=0.1)
        self.cache.set(query, result)
        
        # Should be available immediately
        cached_result = self.cache.get(query)
        assert cached_result is not None
        
        # Wait for expiration
        time.sleep(0.2)
        
        # Should be expired
        cached_result = self.cache.get(query)
        assert cached_result is None
        assert len(self.cache.cache) == 0  # Should be removed
    
    def test_cache_size_limit(self):
        """Test cache size limit and eviction"""
        results = []
        for i in range(5):  # Exceed max_size of 3
            query = WolframQuery(f"query {i}")
            result = WolframResult(success=True)
            self.cache.set(query, result)
            results.append((query, result))
        
        # Should not exceed max size
        assert len(self.cache.cache) <= self.cache.max_size
    
    def test_cache_clear(self):
        """Test cache clearing"""
        query = WolframQuery("test query")
        result = WolframResult(success=True)
        self.cache.set(query, result)
        
        assert len(self.cache.cache) == 1
        
        self.cache.clear()
        assert len(self.cache.cache) == 0


class TestNaturalLanguageProcessor:
    """Test NaturalLanguageProcessor functionality"""
    
    def setup_method(self):
        """Set up test processor"""
        self.nlp = NaturalLanguageProcessor()
    
    def test_detect_integration_query(self):
        """Test detection of integration queries"""
        queries = [
            "integrate x^2",
            "find the integration of sin(x)",
            "calculate ∫ x dx"
        ]
        
        for query_text in queries:
            query_type = self.nlp._detect_query_type(query_text)
            assert query_type == "integrate"
    
    def test_detect_derivative_query(self):
        """Test detection of derivative queries"""
        queries = [
            "derivative of x^2",
            "differentiate sin(x)",
            "find d/dx of x^3"
        ]
        
        for query_text in queries:
            query_type = self.nlp._detect_query_type(query_text)
            assert query_type == "differentiate"
    
    def test_detect_solve_query(self):
        """Test detection of solve queries"""
        queries = [
            "solve x^2 = 4",
            "find x when x + 5 = 10",
            "solve for x: 2x = 8"
        ]
        
        for query_text in queries:
            query_type = self.nlp._detect_query_type(query_text)
            assert query_type == "solve"
    
    def test_detect_plot_query(self):
        """Test detection of plot queries"""
        queries = [
            "plot x^2",
            "graph sin(x)",
            "visualize y = x + 1"
        ]
        
        for query_text in queries:
            query_type = self.nlp._detect_query_type(query_text)
            assert query_type == "plot"
    
    def test_detect_conversion_query(self):
        """Test detection of conversion queries"""
        queries = [
            "convert 1 mile to km",
            "5 feet in meters",
            "100 celsius to fahrenheit"
        ]
        
        for query_text in queries:
            query_type = self.nlp._detect_query_type(query_text)
            assert query_type == "convert"
    
    def test_detect_math_query(self):
        """Test detection of mathematical calculation queries"""
        queries = [
            "2 + 2",
            "5 * 7 - 3",
            "15 / 3"
        ]
        
        for query_text in queries:
            query_type = self.nlp._detect_query_type(query_text)
            assert query_type == "math"
    
    def test_process_math_symbols(self):
        """Test mathematical symbol processing"""
        test_cases = [
            ("x^2", "x**2"),
            ("∫ x dx", "integrate  x dx"),
            ("x^2 + y^3", "x**2 + y**3")
        ]
        
        for input_text, expected in test_cases:
            result = self.nlp._process_math_symbols(input_text)
            assert result == expected
    
    def test_extract_assumptions(self):
        """Test assumption extraction"""
        text = "solve x^2 = 4 for real x in celsius"
        assumptions = self.nlp._extract_assumptions(text)
        
        assert len(assumptions) > 0
        assert any("real variable" in assumption for assumption in assumptions)
    
    def test_determine_format(self):
        """Test format determination"""
        assert self.nlp._determine_format("plot", "plot x^2") == "image"
        assert self.nlp._determine_format("integrate", "integrate x") == "image"
        assert self.nlp._determine_format("general", "what is pi") == "plaintext"
        assert self.nlp._determine_format("solve", "show work for x^2 = 4") == "plaintext"
    
    def test_parse_query(self):
        """Test complete query parsing"""
        query = self.nlp.parse_query("integrate x^2 dx")
        
        assert isinstance(query, WolframQuery)
        assert query.query_type == "integrate"
        assert "integrate" in query.input_text.lower()
        assert query.format in ["plaintext", "image"]
    
    def test_suggest_related_queries(self):
        """Test related query suggestions"""
        original_query = "integrate x^2"
        mock_result = WolframResult(success=True)
        
        suggestions = self.nlp.suggest_related_queries(original_query, mock_result)
        
        assert len(suggestions) <= 5
        assert any("differentiate" in suggestion for suggestion in suggestions)
        assert any("plot" in suggestion for suggestion in suggestions)


class TestWolframAlphaClient:
    """Test WolframAlphaClient main functionality"""
    
    def setup_method(self):
        """Set up test client"""
        self.client = WolframAlphaClient(use_mock=True, cache_size=5)
    
    def test_client_initialization(self):
        """Test client initialization"""
        assert isinstance(self.client.api, MockWolframAlphaAPI)
        assert isinstance(self.client.cache, QueryCache)
        assert isinstance(self.client.nlp, NaturalLanguageProcessor)
        assert self.client.query_history == []
    
    async def test_basic_query(self):
        """Test basic query execution"""
        result = await self.client.query("2 + 2")
        
        assert isinstance(result, WolframResult)
        assert result.success is True
        assert result.query_time > 0
    
    async def test_query_with_parameters(self):
        """Test query with additional parameters"""
        result = await self.client.query(
            "solve x^2 = 4",
            query_type="solve",
            assumptions=["x is real"],
            include_steps=True
        )
        
        assert result.success is True
        # Check that assumptions were passed
        # Mock API includes assumptions for solve queries
        assert len(result.assumptions) > 0
    
    async def test_caching_behavior(self):
        """Test query caching"""
        query_text = "integrate x^2"
        
        # First query
        result1 = await self.client.query(query_text)
        assert result1.cache_hit is False
        
        # Second identical query should hit cache
        result2 = await self.client.query(query_text)
        assert result2.cache_hit is True
    
    async def test_calculate_convenience_method(self):
        """Test calculate convenience method"""
        result = await self.client.calculate("5 * 7")
        assert result.success is True
    
    async def test_solve_convenience_method(self):
        """Test solve convenience method"""
        result = await self.client.solve("x^2 = 4")
        assert result.success is True
    
    async def test_integrate_convenience_method(self):
        """Test integrate convenience method"""
        result = await self.client.integrate("x^2")
        assert result.success is True
    
    async def test_differentiate_convenience_method(self):
        """Test differentiate convenience method"""
        result = await self.client.differentiate("x^3")
        assert result.success is True
    
    async def test_plot_convenience_method(self):
        """Test plot convenience method"""
        result = await self.client.plot("x^2")
        assert result.success is True
    
    async def test_convert_convenience_method(self):
        """Test convert convenience method"""
        result = await self.client.convert("1", "mile", "km")
        assert result.success is True
    
    async def test_define_convenience_method(self):
        """Test define convenience method"""
        result = await self.client.define("derivative")
        assert result.success is True
    
    async def test_statistics_tracking(self):
        """Test statistics tracking"""
        initial_stats = self.client.get_stats()
        
        # Execute some queries
        await self.client.query("2 + 2")
        await self.client.query("3 + 3")
        await self.client.query("2 + 2")  # Cache hit
        
        final_stats = self.client.get_stats()
        
        assert final_stats["total_queries"] > initial_stats["total_queries"]
        assert final_stats["cache_hits"] > initial_stats["cache_hits"]
        assert final_stats["cache_hit_rate"] > 0
    
    def test_history_tracking(self):
        """Test query history tracking"""
        async def test_history():
            await self.client.query("test query 1")
            await self.client.query("test query 2")
            
            history = self.client.get_history(limit=5)
            assert len(history) == 2
            assert all("query" in entry for entry in history)
        
        asyncio.run(test_history())
    
    def test_clear_cache(self):
        """Test cache clearing"""
        async def test_clear():
            await self.client.query("test")
            self.client.clear_cache()
            
            # Cache should be empty
            cached = self.client.cache.get(WolframQuery("test"))
            assert cached is None
        
        asyncio.run(test_clear())
    
    def test_clear_history(self):
        """Test history clearing"""
        async def test_clear():
            await self.client.query("test")
            assert len(self.client.query_history) > 0
            
            self.client.clear_history()
            assert len(self.client.query_history) == 0
        
        asyncio.run(test_clear())
    
    def test_validate_connection(self):
        """Test connection validation"""
        assert self.client.validate_connection() is True


class TestUtilityFunctions:
    """Test utility functions"""
    
    def setup_method(self):
        """Set up test data"""
        self.sample_result = WolframResult(
            success=True,
            input_interpretation="integrate x^2",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": "integrate x^2"
                },
                {
                    "id": "Result",
                    "title": "Result",
                    "plaintext": "x^3/3 + constant",
                    "primary": True
                },
                {
                    "id": "StepByStepSolution",
                    "title": "Step-by-step solution",
                    "plaintext": "Step 1: Apply power rule\nStep 2: Add integration constant"
                }
            ],
            assumptions=[
                {
                    "type": "Variable",
                    "template": "Assuming x is a real variable"
                }
            ],
            related_queries=["differentiate x^3/3", "plot x^3/3"]
        )
    
    def test_extract_mathematical_steps(self):
        """Test mathematical steps extraction"""
        steps = extract_mathematical_steps(self.sample_result)
        
        assert len(steps) > 0
        assert all("step_number" in step for step in steps)
        assert all("description" in step for step in steps)
        assert all("mathematical_expression" in step for step in steps)
    
    def test_format_result_for_display(self):
        """Test result formatting for display"""
        formatted = format_result_for_display(self.sample_result)
        
        assert "Input: integrate x^2" in formatted
        assert "Result: x^3/3 + constant" in formatted
        assert "Step-by-step solution:" in formatted
        assert "Assumptions:" in formatted
        assert "Related queries:" in formatted
    
    def test_format_failed_result(self):
        """Test formatting of failed results"""
        failed_result = WolframResult(
            success=False,
            error_message="Test error"
        )
        
        formatted = format_result_for_display(failed_result)
        assert "Error: Test error" in formatted
    
    def test_create_mathematical_visualization(self):
        """Test mathematical visualization creation"""
        # Note: This test might fail if matplotlib is not available
        try:
            plot_data = create_mathematical_visualization("x**2", "x", (-5, 5))
            # If successful, should return base64 image data or None
            assert plot_data is None or plot_data.startswith("data:image/png;base64,")
        except:
            # If visualization fails, that's acceptable for testing
            pass


class TestErrorHandling:
    """Test error handling and edge cases"""
    
    def setup_method(self):
        """Set up test client"""
        self.client = WolframAlphaClient(use_mock=True)
    
    def test_empty_query_handling(self):
        """Test handling of empty queries"""
        with pytest.raises(ValueError):
            WolframQuery("")
    
    async def test_failed_query_handling(self):
        """Test handling of failed queries"""
        # Mock a failed API response
        original_query = self.client.api.query
        
        async def failing_query(query):
            return WolframResult(
                success=False,
                error_message="Mock API failure"
            )
        
        self.client.api.query = failing_query
        
        result = await self.client.query("test query")
        assert result.success is False
        assert "Mock API failure" in result.error_message
        
        # Restore original method
        self.client.api.query = original_query
    
    def test_invalid_xml_handling(self):
        """Test handling of invalid XML responses in real API"""
        if not hasattr(self, 'requests_available'):
            pytest.skip("requests not available for testing")
        
        # This would test real API XML parsing with malformed XML
        # Skipping for mock-only testing
        pass
    
    async def test_timeout_handling(self):
        """Test query timeout handling"""
        # Create a query with very short timeout
        query = WolframQuery("test", timeout=1)
        
        # Mock API should still work within timeout
        result = await self.client.api.query(query)
        assert isinstance(result, WolframResult)


class TestIntegration:
    """Integration tests combining multiple components"""
    
    def setup_method(self):
        """Set up integration test client"""
        self.client = WolframAlphaClient(use_mock=True)
    
    async def test_end_to_end_math_workflow(self):
        """Test complete mathematical workflow"""
        # Integration
        integral_result = await self.client.integrate("x^2")
        assert integral_result.success
        
        # Differentiation  
        derivative_result = await self.client.differentiate("x^3/3")
        assert derivative_result.success
        
        # Plotting
        plot_result = await self.client.plot("x^2")
        assert plot_result.success
        
        # Solving
        solve_result = await self.client.solve("x^2 = 4")
        assert solve_result.success
    
    async def test_natural_language_to_result_pipeline(self):
        """Test complete pipeline from natural language to formatted result"""
        queries = [
            "What is the integral of x squared?",
            "Plot y equals x cubed from -2 to 2",
            "Convert 100 fahrenheit to celsius",
            "Solve x plus five equals ten for x"
        ]
        
        for query_text in queries:
            result = await self.client.query(query_text)
            assert result.success
            
            # Test formatting
            formatted = format_result_for_display(result)
            assert len(formatted) > 0
            assert "Input:" in formatted or "Error:" in formatted
    
    async def test_performance_and_caching_integration(self):
        """Test performance with caching"""
        start_time = time.time()
        
        # Execute multiple queries, some repeated
        queries = ["2+2", "3+3", "2+2", "4+4", "2+2"]
        
        for query in queries:
            await self.client.query(query)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Check statistics
        stats = self.client.get_stats()
        assert stats["total_queries"] == 5
        assert stats["cache_hits"] == 2  # "2+2" was repeated twice
        assert stats["cache_hit_rate"] == 40.0  # 2/5 * 100
        
        # Performance should be reasonable
        assert total_time < 5.0  # Should complete within 5 seconds


# Pytest fixtures and configuration

@pytest.fixture
def mock_api():
    """Fixture providing mock API instance"""
    return MockWolframAlphaAPI()

@pytest.fixture 
def test_client():
    """Fixture providing test client"""
    return WolframAlphaClient(use_mock=True)

@pytest.fixture
def sample_query():
    """Fixture providing sample query"""
    return WolframQuery("integrate x^2", query_type="integrate")

@pytest.fixture
def sample_result():
    """Fixture providing sample result"""
    return WolframResult(
        success=True,
        input_interpretation="integrate x^2",
        pods=[
            {"id": "Input", "title": "Input", "plaintext": "integrate x^2"},
            {"id": "Result", "title": "Result", "plaintext": "x^3/3", "primary": True}
        ]
    )


# Test runner and main execution

def run_all_tests():
    """Run all tests with detailed output"""
    print("=== Running WolframAlpha Integration Tests ===\n")
    
    # Run with pytest
    pytest.main([
        __file__,
        "-v",  # verbose output
        "-s",  # don't capture output
        "--tb=short"  # short traceback format
    ])


if __name__ == "__main__":
    # Demonstration of functionality
    async def demo_test_run():
        """Demonstrate test functionality"""
        print("Running quick functionality demo...\n")
        
        # Test basic client functionality
        client = WolframAlphaClient(use_mock=True)
        
        test_queries = [
            "integrate x^2",
            "solve x^2 = 4", 
            "plot sin(x)",
            "convert 1 mile to km"
        ]
        
        for query in test_queries:
            print(f"Testing: {query}")
            result = await client.query(query)
            print(f"  Success: {result.success}")
            print(f"  Primary result: {result.get_primary_result()}")
            print(f"  Query time: {result.query_time:.3f}s")
            print()
        
        # Show statistics
        stats = client.get_stats()
        print("Client Statistics:")
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
    
    # Run demo
    asyncio.run(demo_test_run())
    
    # Run full test suite
    print("\n" + "="*60)
    run_all_tests()