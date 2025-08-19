# WolframAlpha Integration for Anthropic Cookbook

A comprehensive Python implementation for integrating WolframAlpha's computational intelligence with Claude and other AI systems. This implementation provides natural language query processing, mathematical computations, data visualization, and educational step-by-step solutions.

## Features

### Core Functionality
- **Natural Language Processing**: Convert natural language queries into structured WolframAlpha queries
- **Multiple Result Formats**: Support for text, image, MathML, and audio results
- **Step-by-Step Solutions**: Extract educational step-by-step mathematical solutions
- **Mathematical Computations**: Handle integration, differentiation, equation solving, and more
- **Data Visualization**: Generate and process mathematical plots and graphs
- **Unit Conversions**: Convert between various units (temperature, distance, weight, etc.)
- **Query Assumptions**: Handle and process WolframAlpha assumptions
- **Related Queries**: Generate suggestions for follow-up queries

### Advanced Features
- **Query Caching**: In-memory caching with TTL and size limits
- **Timeout and Retry Logic**: Robust error handling and timeout management
- **Mock API**: Complete mock implementation for testing and development
- **Performance Monitoring**: Track query statistics and response times
- **Query History**: Maintain history of recent queries and results

## Installation and Setup

### Prerequisites
```bash
pip install requests pillow matplotlib numpy sympy
```

### Optional Dependencies (for visualization)
```bash
pip install matplotlib numpy
```

### API Key Setup
1. Sign up for a WolframAlpha API account at https://products.wolframalpha.com/api/
2. Get your App ID from the developer dashboard
3. Initialize the client with your App ID:

```python
from wolframalpha_integration import WolframAlphaClient

# For production use with real API
client = WolframAlphaClient(app_id="YOUR_WOLFRAM_APP_ID")

# For development/testing with mock API
client = WolframAlphaClient(use_mock=True)
```

## Quick Start

### Basic Usage

```python
import asyncio
from wolframalpha_integration import WolframAlphaClient

async def main():
    # Initialize client (using mock for demo)
    client = WolframAlphaClient(use_mock=True)
    
    # Basic query
    result = await client.query("integrate x^2")
    print(f"Result: {result.get_primary_result()}")
    
    # Get step-by-step solution
    steps = result.get_step_by_step()
    for i, step in enumerate(steps, 1):
        print(f"Step {i}: {step}")

asyncio.run(main())
```

### Convenience Methods

```python
async def mathematical_examples():
    client = WolframAlphaClient(use_mock=True)
    
    # Mathematical operations
    calc_result = await client.calculate("2^10 + sqrt(144)")
    integral_result = await client.integrate("x^2 + 3x", "x") 
    derivative_result = await client.differentiate("x^3 + 2x^2", "x")
    solution_result = await client.solve("x^2 + 5x + 6 = 0")
    
    # Plotting
    plot_result = await client.plot("sin(x) + cos(x)", domain="-2π to 2π")
    
    # Unit conversion
    conversion_result = await client.convert("100", "fahrenheit", "celsius")
    
    # Definitions
    definition_result = await client.define("derivative")

asyncio.run(mathematical_examples())
```

## API Reference

### Core Classes

#### WolframAlphaClient
Main client class for interacting with WolframAlpha.

**Constructor Parameters:**
- `app_id` (str, optional): WolframAlpha API App ID
- `use_mock` (bool): Use mock API for testing (default: False)
- `cache_size` (int): Maximum cache entries (default: 1000)
- `cache_ttl_minutes` (int): Cache TTL in minutes (default: 60)

**Methods:**
```python
async def query(text: str, query_type: str = None, assumptions: List[str] = None, 
               include_steps: bool = False, **kwargs) -> WolframResult

async def calculate(expression: str) -> WolframResult
async def solve(equation: str, variable: str = "x") -> WolframResult  
async def integrate(expression: str, variable: str = "x") -> WolframResult
async def differentiate(expression: str, variable: str = "x") -> WolframResult
async def plot(expression: str, variable: str = "x", domain: str = None) -> WolframResult
async def convert(value: str, from_unit: str, to_unit: str) -> WolframResult
async def define(term: str) -> WolframResult

def get_stats() -> Dict[str, Any]
def get_history(limit: int = 10) -> List[Dict[str, Any]]
def clear_cache() -> None
def clear_history() -> None
def validate_connection() -> bool
```

#### WolframQuery
Represents a structured query to WolframAlpha.

**Attributes:**
- `input_text` (str): The query text
- `query_type` (str): Type of query (general, math, plot, solve, etc.)
- `assumptions` (List[str]): Query assumptions
- `include_pod_ids` (List[str]): Specific pods to include
- `exclude_pod_ids` (List[str]): Specific pods to exclude
- `format` (str): Result format (plaintext, image, mathml, etc.)
- `timeout` (int): Query timeout in seconds
- `use_cache` (bool): Whether to use caching
- `max_width` (int): Maximum image width

#### WolframResult
Represents results from WolframAlpha.

**Attributes:**
- `success` (bool): Whether query succeeded
- `input_interpretation` (str): How WolframAlpha interpreted the input
- `pods` (List[Dict]): Result pods containing data
- `assumptions` (List[Dict]): Assumptions made by WolframAlpha
- `related_queries` (List[str]): Suggested related queries
- `warnings` (List[str]): Any warnings
- `error_message` (str): Error message if failed
- `query_time` (float): Time taken for query
- `cache_hit` (bool): Whether result came from cache

**Methods:**
```python
def get_primary_result() -> Optional[str]
def get_step_by_step() -> List[str] 
def get_plots() -> List[str]
def to_dict() -> Dict[str, Any]
```

## Advanced Usage

### Custom Query Types

```python
# Specialized queries with custom parameters
query = WolframQuery(
    input_text="integrate sin(x)*cos(x) dx",
    query_type="integrate",
    assumptions=["x is real"],
    include_pod_ids=["IndefiniteIntegral", "StepByStep"],
    format="image",
    timeout=30
)

result = await client.api.query(query)
```

### Natural Language Processing

```python
from wolframalpha_integration import NaturalLanguageProcessor

nlp = NaturalLanguageProcessor()

# Parse natural language into structured query
query = nlp.parse_query("What is the integral of x squared plus three x?")
print(f"Detected type: {query.query_type}")
print(f"Processed text: {query.input_text}")
print(f"Assumptions: {query.assumptions}")

# Generate related queries
result = await client.query("integrate x^2")
related = nlp.suggest_related_queries("integrate x^2", result)
print(f"Related queries: {related}")
```

### Caching Configuration

```python
# Custom cache configuration
client = WolframAlphaClient(
    app_id="your-app-id",
    cache_size=500,  # Maximum 500 cached results
    cache_ttl_minutes=30  # Cache expires after 30 minutes
)

# Disable caching for specific query
result = await client.query("current time", use_cache=False)

# Clear cache manually
client.clear_cache()
```

### Error Handling

```python
async def robust_query(client, query_text):
    try:
        result = await client.query(query_text, timeout=10)
        
        if not result.success:
            print(f"Query failed: {result.error_message}")
            return None
            
        if result.warnings:
            print(f"Warnings: {result.warnings}")
            
        return result
        
    except Exception as e:
        print(f"Exception during query: {e}")
        return None
```

### Statistics and Monitoring

```python
# Get performance statistics
stats = client.get_stats()
print(f"Total queries: {stats['total_queries']}")
print(f"Cache hit rate: {stats['cache_hit_rate']:.1f}%")
print(f"Success rate: {stats['success_rate']:.1f}%")
print(f"Average response time: {stats['average_response_time']:.3f}s")

# Get query history
history = client.get_history(limit=5)
for entry in history:
    print(f"{entry['query']} -> {entry['success']}")
```

## Testing

The implementation includes comprehensive tests covering all functionality:

### Running Tests

```bash
# Run all tests
python -m pytest test_wolframalpha_integration.py -v

# Run specific test class
python -m pytest test_wolframalpha_integration.py::TestWolframAlphaClient -v

# Run with coverage
python -m pytest test_wolframalpha_integration.py --cov=wolframalpha_integration
```

### Test Categories

1. **Unit Tests**: Test individual components (WolframQuery, WolframResult, etc.)
2. **API Tests**: Test both mock and real API implementations
3. **Integration Tests**: Test complete workflows and component interactions
4. **Performance Tests**: Test caching, timeout handling, and performance
5. **Error Handling Tests**: Test edge cases and error conditions

### Mock API for Development

The implementation includes a comprehensive mock API that simulates real WolframAlpha responses:

```python
# Use mock API for development
client = WolframAlphaClient(use_mock=True)

# Mock API provides realistic responses for:
# - Integration queries
# - Derivative calculations  
# - Equation solving
# - Plotting requests
# - Unit conversions
# - General calculations
```

## Examples and Use Cases

### Educational Mathematics

```python
async def math_tutoring_example():
    client = WolframAlphaClient(use_mock=True)
    
    # Get step-by-step solution
    result = await client.solve("x^2 + 5x + 6 = 0", include_steps=True)
    
    print("Problem: x² + 5x + 6 = 0")
    print(f"Answer: {result.get_primary_result()}")
    
    steps = result.get_step_by_step()
    print("\nStep-by-step solution:")
    for i, step in enumerate(steps, 1):
        print(f"{i}. {step}")
    
    # Show related problems
    if result.related_queries:
        print("\nRelated problems to try:")
        for query in result.related_queries[:3]:
            print(f"  - {query}")

asyncio.run(math_tutoring_example())
```

### Data Analysis Support

```python
async def data_analysis_example():
    client = WolframAlphaClient(use_mock=True)
    
    # Statistical calculations
    stats_result = await client.query("mean, median, mode of 1,2,3,4,5,5,6")
    
    # Unit conversions for data
    conversion_result = await client.convert("100", "miles", "kilometers")
    
    # Mathematical modeling
    model_result = await client.query("fit polynomial to points (1,2), (2,5), (3,10)")
    
    print("Data Analysis Results:")
    print(f"Statistics: {stats_result.get_primary_result()}")
    print(f"Conversion: {conversion_result.get_primary_result()}")
    print(f"Model: {model_result.get_primary_result()}")

asyncio.run(data_analysis_example())
```

### Scientific Computing

```python
async def scientific_computing_example():
    client = WolframAlphaClient(use_mock=True)
    
    # Complex mathematical operations
    operations = [
        "integrate e^(-x^2) from -infinity to infinity",
        "Taylor series of sin(x) around x=0",
        "eigenvalues of matrix [[1,2],[3,4]]",
        "Fourier transform of e^(-x^2)"
    ]
    
    for operation in operations:
        result = await client.query(operation)
        print(f"Query: {operation}")
        print(f"Result: {result.get_primary_result()}")
        
        # Get visual representation if available
        plots = result.get_plots()
        if plots:
            print(f"Visualization available: {plots[0]}")
        print("-" * 50)

asyncio.run(scientific_computing_example())
```

## Utility Functions

### Result Formatting

```python
from wolframalpha_integration import format_result_for_display

result = await client.query("integrate x^2")
formatted_output = format_result_for_display(result)
print(formatted_output)
```

### Mathematical Step Extraction

```python
from wolframalpha_integration import extract_mathematical_steps

result = await client.solve("x^2 + 3x + 2 = 0", include_steps=True)
steps = extract_mathematical_steps(result)

for step in steps:
    print(f"Step {step['step_number']}: {step['description']}")
    print(f"Expression: {step['mathematical_expression']}")
```

### Visualization Support

```python
from wolframalpha_integration import create_mathematical_visualization

# Create simple plot (requires matplotlib)
plot_data = create_mathematical_visualization("x**2", "x", (-5, 5))
if plot_data:
    print("Plot created as base64 data")
    # plot_data contains base64 encoded PNG image
```

## Configuration and Customization

### Environment Variables

```bash
# Set default WolframAlpha App ID
export WOLFRAM_APP_ID="your-app-id-here"

# Set default cache configuration  
export WOLFRAM_CACHE_SIZE=1000
export WOLFRAM_CACHE_TTL=60
```

### Custom API Implementation

```python
from wolframalpha_integration import WolframAlphaAPI, WolframQuery, WolframResult

class CustomWolframAPI(WolframAlphaAPI):
    async def query(self, wolfram_query: WolframQuery) -> WolframResult:
        # Custom implementation
        # Could integrate with different API endpoints,
        # add custom preprocessing, etc.
        pass
    
    def validate_api_key(self) -> bool:
        # Custom validation logic
        return True

# Use custom API
client = WolframAlphaClient()
client.api = CustomWolframAPI()
```

## Performance Considerations

### Optimization Tips

1. **Use Caching**: Enable caching for repeated queries
2. **Limit Result Size**: Use `max_width` and pod filtering to reduce response size
3. **Appropriate Timeouts**: Set reasonable timeouts for your use case
4. **Batch Processing**: Group related queries when possible
5. **Mock for Development**: Use mock API during development to avoid API limits

### Resource Management

```python
# Efficient resource usage
client = WolframAlphaClient(
    app_id="your-app-id",
    cache_size=100,  # Smaller cache for memory-constrained environments
    cache_ttl_minutes=10  # Shorter TTL for frequently changing data
)

# Clean up resources
client.clear_cache()
client.clear_history()
```

## Integration with AI Systems

### Claude Integration Example

```python
async def claude_wolfram_integration(user_query: str):
    """Example of integrating with Claude for enhanced mathematical reasoning"""
    
    client = WolframAlphaClient(app_id="your-app-id")
    
    # Check if query needs computational support
    computational_keywords = ["calculate", "solve", "integrate", "plot", "convert"]
    
    if any(keyword in user_query.lower() for keyword in computational_keywords):
        # Use WolframAlpha for computational queries
        wolfram_result = await client.query(user_query)
        
        if wolfram_result.success:
            # Format results for Claude
            formatted_result = format_result_for_display(wolfram_result)
            
            # Return structured response
            return {
                "computational_result": formatted_result,
                "primary_answer": wolfram_result.get_primary_result(),
                "step_by_step": wolfram_result.get_step_by_step(),
                "visualizations": wolfram_result.get_plots(),
                "related_queries": wolfram_result.related_queries
            }
    
    return None
```

### Jupyter Notebook Integration

```python
# Display results in Jupyter notebooks
from IPython.display import Image, display, Markdown

async def notebook_wolfram_query(query: str):
    client = WolframAlphaClient(use_mock=True)
    result = await client.query(query, format="image")
    
    # Display formatted text
    display(Markdown(f"**Query:** {query}"))
    display(Markdown(f"**Result:** {result.get_primary_result()}"))
    
    # Display plots if available
    plots = result.get_plots()
    if plots:
        for plot_url in plots:
            display(Image(url=plot_url))
    
    # Show step-by-step if available
    steps = result.get_step_by_step()
    if steps:
        display(Markdown("**Step-by-step solution:**"))
        for i, step in enumerate(steps, 1):
            display(Markdown(f"{i}. {step}"))
```

## Troubleshooting

### Common Issues

1. **API Key Issues**
   ```python
   # Validate API key
   if not client.validate_connection():
       print("Invalid API key or connection issue")
   ```

2. **Timeout Issues**
   ```python
   # Increase timeout for complex queries
   result = await client.query("complex query", timeout=60)
   ```

3. **Memory Usage**
   ```python
   # Reduce cache size for memory-constrained environments
   client = WolframAlphaClient(cache_size=50)
   ```

4. **Rate Limiting**
   ```python
   # Add delays between queries if hitting rate limits
   import asyncio
   
   queries = ["query1", "query2", "query3"]
   for query in queries:
       result = await client.query(query)
       await asyncio.sleep(1)  # 1 second delay
   ```

### Debug Mode

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

# Client will log detailed information about queries and responses
client = WolframAlphaClient(app_id="your-app-id")
```

## Contributing

This implementation is part of the Anthropic Cookbook. To contribute:

1. Follow the existing code style and patterns
2. Add comprehensive tests for new functionality
3. Update documentation for any API changes
4. Ensure mock API supports new features for testing

## License

MIT License - see the Anthropic Cookbook for full license details.

## Support

For issues with this implementation, please refer to the Anthropic Cookbook repository. For WolframAlpha API issues, consult the official WolframAlpha API documentation.