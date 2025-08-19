# Tool Use Implementations

This directory contains production-ready implementations of the Anthropic Cookbook's tool use examples. Each module provides comprehensive functionality with error handling, logging, type validation, and extensive testing.

## Implementations Overview

### 1. Customer Service Agent (`customer_service_agent.py`)

A sophisticated customer service chatbot that can handle various customer inquiries using Claude's tool use capabilities.

**Features:**
- Customer information lookup
- Order details retrieval
- Order cancellation processing
- Customer information updates
- Order history viewing
- Comprehensive error handling and logging

**Key Classes:**
- `CustomerServiceAgent`: Main agent class with Claude integration
- `CustomerDatabase`: Simulated database for customer and order data
- `Customer` & `Order`: Data models for entities

**Usage Example:**
```python
from customer_service_agent import CustomerServiceAgent

# Initialize agent
agent = CustomerServiceAgent(api_key="your_api_key")

# Handle customer inquiry
response = agent.handle_customer_inquiry(
    "Hi, I'm customer C001 and I'd like to know my account information."
)
print(response)
```

### 2. Memory System (`memory_system.py`)

Advanced memory management systems for long-running conversations and tasks.

**Memory Types:**
- **Simple Memory**: String-based memory with read, write, and edit operations
- **Compactify Memory**: Automatic conversation summarization when memory gets full
- **File-Based Memory**: Hierarchical file system for organizing information

**Key Classes:**
- `MemoryManager`: High-level coordinator for different memory types
- `SimpleMemoryTool`: Basic string-based memory
- `CompactifyMemoryTool`: Automatic memory compression
- `FileBasedMemoryTool`: Hierarchical file-based memory

**Usage Example:**
```python
from memory_system import MemoryManager, MemoryType

# Initialize memory manager
manager = MemoryManager(api_key="your_api_key")

# Use simple memory
await manager.process_memory_operation(
    action="write",
    content="Important information to remember"
)

# Switch to file-based memory
manager.switch_memory_type(MemoryType.FILE_BASED)
await manager.process_memory_operation(
    action="create",
    path="notes/meeting.txt",
    content="Meeting notes from today"
)
```

### 3. Parallel Tools (`parallel_tools.py`)

Efficient parallel tool execution system with batch processing capabilities.

**Features:**
- Concurrent tool execution using ThreadPoolExecutor
- Batch tool for grouping multiple tool calls
- Built-in tools: weather, time, news, stock prices
- Comprehensive execution monitoring and statistics
- Error handling and timeout management

**Key Classes:**
- `BatchToolManager`: Main manager with Claude integration
- `ParallelToolExecutor`: Handles concurrent tool execution
- `ToolRegistry`: Manages available tools and their schemas

**Usage Example:**
```python
from parallel_tools import BatchToolManager

# Initialize manager
manager = BatchToolManager(api_key="your_api_key")

# Chat with parallel tool capabilities
response = manager.chat_with_parallel_tools(
    "What's the weather and time in San Francisco, and get me the stock price for AAPL?"
)
print(response)

# Get execution statistics
stats = manager.get_execution_statistics()
print(f"Success rate: {stats['success_rate']:.2%}")
```

### 4. Pydantic Tools (`pydantic_tools.py`)

Type-validated tool integration using Pydantic models for robust data validation.

**Features:**
- Comprehensive data validation using Pydantic models
- Support for notes, tasks, contacts, and meetings
- Detailed validation error reporting
- Enum-based categories and priorities
- Email and phone number validation

**Key Classes:**
- `PydanticToolsManager`: Main manager with validation
- `PydanticToolRegistry`: Tool registry with Pydantic integration
- Data models: `Note`, `Task`, `ContactInfo`, `MeetingInfo`, `Author`

**Usage Example:**
```python
from pydantic_tools import PydanticToolsManager

# Initialize manager
manager = PydanticToolsManager(api_key="your_api_key")

# Chat with validated tools
response = manager.chat_with_validation("""
Save a note with these details:
Title: Project Planning
Content: Discussed Q4 roadmap and resource allocation
Author: John Doe (john@company.com)
Priority: high
Tags: planning, Q4
""")
print(response)
```

### 5. Tool Choice (`tool_choice.py`)

Comprehensive tool choice strategies implementation controlling how Claude selects and uses tools.

**Strategies:**
- **AUTO**: Let Claude decide whether to use tools
- **TOOL**: Force Claude to use a specific tool
- **ANY**: Force Claude to use one of the available tools

**Features:**
- Built-in tools: web search, calculator, sentiment analysis, note saving, weather
- Strategy comparison and analysis
- Conversation tracking and statistics
- Comprehensive testing scenarios

**Key Classes:**
- `ToolChoiceManager`: Main manager for strategy implementation
- `ToolRepository`: Registry of available tools
- `ToolChoiceStrategy`: Enum defining available strategies

**Usage Example:**
```python
from tool_choice import ToolChoiceManager, ToolChoiceStrategy

# Initialize manager
manager = ToolChoiceManager(api_key="your_api_key")

# Use AUTO strategy (Claude decides)
response = manager.chat_with_auto_choice(
    "What are the latest developments in AI for 2024?"
)

# Force use of sentiment analysis tool
response = manager.chat_with_forced_tool(
    "This is an amazing product!",
    forced_tool="analyze_sentiment"
)

# Force use of any available tool
response = manager.chat_with_any_tool(
    "Help me with something"
)

# Compare all strategies
results = manager.demonstrate_all_strategies("I love this new feature!")
```

## Installation and Setup

1. **Prerequisites:**
   ```bash
   cd /path/to/cookbook_implementations
   source venv/bin/activate  # Activate virtual environment
   ```

2. **Environment Variables:**
   Create a `.env` file with your Anthropic API key:
   ```
   ANTHROPIC_API_KEY=your_api_key_here
   ```

3. **Dependencies:**
   All required dependencies are already installed in the virtual environment, including:
   - `anthropic` - Anthropic API client
   - `pydantic` - Data validation
   - `python-dotenv` - Environment variable management
   - `pytest` - Testing framework
   - `beautifulsoup4` - HTML parsing (for memory system)

## Running Tests

### Run All Tests
```bash
cd tool_use
python run_tests.py
```

### Run Specific Module Tests
```bash
# Test customer service agent
python run_tests.py --module customer_service

# Test memory system
python run_tests.py --module memory

# Test parallel tools
python run_tests.py --module parallel

# Test Pydantic tools
python run_tests.py --module pydantic

# Test tool choice
python run_tests.py --module tool_choice
```

### Run with Coverage
```bash
python run_tests.py --coverage
```

### Run Specific Test Files
```bash
python run_tests.py --files test_customer_service_agent.py test_memory_system.py
```

## Testing Framework

Each implementation includes comprehensive test coverage:

- **Unit Tests**: Test individual components and functions
- **Integration Tests**: Test complete workflows and interactions
- **Error Handling Tests**: Verify proper error handling and validation
- **Mock Tests**: Test with mocked external dependencies
- **Data Model Tests**: Validate Pydantic models and data structures

### Test Files
- `test_customer_service_agent.py` - Customer service functionality
- `test_memory_system.py` - Memory management systems
- `test_parallel_tools.py` - Parallel tool execution
- `test_pydantic_tools.py` - Pydantic validation and tools
- `test_tool_choice.py` - Tool choice strategies

## Architecture and Design Patterns

### Common Patterns

1. **Factory Pattern**: Used in MemoryManager for creating different memory types
2. **Strategy Pattern**: Implemented in ToolChoiceManager for different selection strategies
3. **Registry Pattern**: Used in tool registries for managing available tools
4. **Builder Pattern**: Used in tool schema construction
5. **Observer Pattern**: Implemented in logging and operation tracking

### Error Handling

All implementations include robust error handling:
- Custom exception classes for specific error types
- Comprehensive logging with different levels
- Graceful degradation when external services fail
- Detailed error messages and validation feedback

### Logging

Consistent logging throughout all modules:
- INFO level for successful operations
- ERROR level for failures and exceptions
- DEBUG level for detailed execution traces
- Structured logging with timestamps and context

## Production Considerations

### Security
- Input sanitization in calculator tool
- SQL injection prevention in database operations
- API key protection and environment variable usage
- Safe evaluation of mathematical expressions

### Performance
- Concurrent execution in parallel tools
- Memory-efficient string operations
- Connection pooling and reuse where applicable
- Caching of frequently used tool schemas

### Scalability
- Modular design allows for easy extension
- Plugin architecture for adding new tools
- Configurable limits and timeouts
- Support for different Claude model versions

### Monitoring
- Comprehensive metrics collection
- Execution time tracking
- Success/failure rate monitoring
- Tool usage statistics

## Extending the Implementations

### Adding New Tools
```python
# Example: Adding a new tool to parallel tools
def new_custom_tool(param1: str, param2: int) -> str:
    return f"Custom result: {param1} - {param2}"

schema = {
    "name": "custom_tool",
    "description": "A custom tool for demonstration",
    "input_schema": {
        "type": "object",
        "properties": {
            "param1": {"type": "string"},
            "param2": {"type": "integer"}
        },
        "required": ["param1", "param2"]
    }
}

# Register with parallel tools
manager.executor.registry.register_tool("custom_tool", new_custom_tool, schema)
```

### Adding New Memory Types
```python
# Example: Creating a custom memory implementation
class DatabaseMemoryTool(BaseMemoryTool):
    async def execute(self, **kwargs):
        # Custom database-backed memory implementation
        pass
```

### Adding New Validation Models
```python
# Example: New Pydantic model
class Project(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    start_date: date
    team_members: List[str]
    
    @validator('start_date')
    def validate_start_date(cls, v):
        if v < date.today():
            raise ValueError('Start date cannot be in the past')
        return v
```

## Troubleshooting

### Common Issues

1. **API Key Errors**
   - Ensure `ANTHROPIC_API_KEY` is set in environment or `.env` file
   - Verify API key has necessary permissions

2. **Import Errors**
   - Ensure virtual environment is activated
   - Check that all dependencies are installed

3. **Test Failures**
   - Run tests with verbose output: `python run_tests.py -v`
   - Check that mock objects are properly configured

4. **Memory Issues**
   - Monitor memory usage in long-running conversations
   - Use compactify memory for automatic cleanup

5. **Timeout Issues**
   - Adjust timeout settings in parallel tool executor
   - Consider using async operations for long-running tasks

### Debug Mode

Enable debug logging for detailed troubleshooting:
```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

## Contributing

When extending these implementations:

1. Follow existing code patterns and architecture
2. Add comprehensive tests for new functionality
3. Update documentation and examples
4. Ensure proper error handling and logging
5. Validate with type hints and Pydantic models where appropriate

## License and Usage

These implementations are provided as production-ready examples based on the Anthropic Cookbook. They demonstrate best practices for:

- Tool use with Claude
- Error handling and validation
- Testing and documentation
- Production deployment considerations

Use these as starting points for your own Claude tool use implementations!