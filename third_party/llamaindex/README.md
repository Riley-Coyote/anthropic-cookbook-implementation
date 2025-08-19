# LlamaIndex Anthropic Integration

A comprehensive, production-ready implementation of LlamaIndex patterns using Anthropic's Claude models. This package provides all the functionality demonstrated in the Anthropic Cookbook LlamaIndex notebooks, enhanced with robust error handling, mock implementations for testing, and comprehensive evaluation frameworks.

## Features

### 🔧 Core Integrations
- **Anthropic Claude LLM Integration**: Full support for Claude 3 family models (Opus, Sonnet, Haiku)
- **Mock Implementations**: Complete mock ecosystem for development and testing without API dependencies
- **Flexible Configuration**: Environment-based configuration with development and production presets
- **Usage Tracking**: Built-in API usage monitoring and cost estimation

### 📚 RAG Systems
- **Basic RAG**: Document indexing, vector search, and context-aware response generation
- **Router Query Engines**: Intelligent query routing to specialized engines
- **SubQuestion Query Engines**: Complex multi-document query decomposition
- **Multi-Document Agents**: Hierarchical agents for large document collections

### 🤖 Intelligent Agents
- **ReAct Agents**: Reasoning and acting agents with tool integration
- **Calculator Tools**: Mathematical computation capabilities
- **RAG Tools**: Document query and analysis tools
- **Custom Tool Framework**: Easy integration of custom tools

### 🖼️ Multi-Modal Processing
- **Image Analysis**: Claude's vision capabilities for image understanding
- **Structured Data Extraction**: Pydantic model-based data extraction from images
- **Document Processing**: Analysis of charts, tables, forms, and receipts
- **Multi-Image Support**: Processing and comparison of multiple images

### 📊 Evaluation Framework
- **Comprehensive Metrics**: Relevance, faithfulness, and context precision evaluation
- **Batch Evaluation**: Efficient testing of multiple scenarios
- **Test Suite Management**: Organized test case creation and management
- **Performance Tracking**: Detailed performance and accuracy reporting

## Quick Start

### Installation

```bash
# Install core dependencies
pip install -r requirements.txt

# For full functionality with real LlamaIndex (optional)
pip install llama-index llama-index-llms-anthropic llama-index-embeddings-huggingface
```

### Basic Usage

```python
from llamaindex import BasicRAGWithLlamaIndex, get_default_config

# Setup with mock components (no API key required)
config = get_default_config("development")
rag = BasicRAGWithLlamaIndex(config)
rag.setup_pipeline()

# Query the system
response = rag.query("What did the author do growing up?")
print(response)
```

### Production Usage

```python
import os
from llamaindex import BasicRAGWithLlamaIndex, get_default_config

# Set your Anthropic API key
os.environ['ANTHROPIC_API_KEY'] = 'your-api-key-here'

# Setup with real components
config = get_default_config("production")
config.use_mock = False

rag = BasicRAGWithLlamaIndex(config)
rag.setup_pipeline()

response = rag.query("Your question here")
print(response)
```

## Examples

### ReAct Agent with Tools

```python
from llamaindex.react_agent import ReActAgentDemo

# Create and run agent demo
demo = ReActAgentDemo(use_mock=True)
demo.run_all_demos()
```

### Multi-Modal Image Analysis

```python
from llamaindex.multi_modal import AnthropicMultiModalSystem
from llamaindex.mock import MockImageDocument

# Setup multi-modal system
mm_system = AnthropicMultiModalSystem(use_mock=True)

# Create image document
image_doc = MockImageDocument(image_path="path/to/image.png")

# Analyze image
response = mm_system.analyze_image(
    image_doc, 
    "Describe this image in detail"
)
print(response)
```

### Evaluation Framework

```python
from llamaindex.evaluation import ComprehensiveEvaluator, EvaluationSuite

# Setup evaluator
config = get_default_config("development")
evaluator = ComprehensiveEvaluator(config)

# Create test suite
suite = evaluator.create_rag_test_suite()

# Define system to test
def my_qa_system(query: str) -> str:
    return "Generated response"

# Run evaluation
report = evaluator.evaluate_suite(suite, my_qa_system)
print(f"Average scores: {report['summary_statistics']}")
```

## Configuration

### Environment Variables

```bash
# Required for production use
export ANTHROPIC_API_KEY="your-api-key-here"

# Optional configuration
export LLAMAINDEX_VERBOSE="true"
export LLAMAINDEX_CHUNK_SIZE="1024"
export LLAMAINDEX_SIMILARITY_TOP_K="5"
```

### Configuration Presets

```python
from llamaindex import get_default_config

# Development (mock components, verbose logging)
dev_config = get_default_config("development")

# Production (real components, optimized settings)
prod_config = get_default_config("production")

# Basic (default settings)
basic_config = get_default_config("basic")

# Custom configuration
from llamaindex.core.config import LlamaIndexConfig, ModelType

custom_config = LlamaIndexConfig(
    model_type=ModelType.CLAUDE_3_SONNET,  # Cheaper model
    temperature=0.1,
    chunk_size=1024,
    similarity_top_k=5,
    use_mock=False,
    verbose=True
)
```

## Architecture

### Package Structure

```
llamaindex/
├── core/                          # Core integration and base classes
│   ├── anthropic_integration.py   # Main integration with Anthropic
│   ├── base_classes.py           # Abstract base classes
│   ├── config.py                 # Configuration management
│   └── utils.py                  # Utility functions
├── mock/                          # Mock implementations
│   ├── mock_llm.py               # Mock language models
│   ├── mock_embeddings.py        # Mock embedding models
│   ├── mock_multimodal.py        # Mock multi-modal processing
│   ├── mock_vector_store.py      # Mock vector storage
│   └── mock_documents.py         # Mock document handling
├── examples/                      # Example implementations
├── tests/                         # Test suite
├── basic_rag.py                  # Basic RAG implementation
├── react_agent.py                # ReAct agent implementation
├── router_query_engine.py        # Router query engine
├── subquestion_query_engine.py   # SubQuestion query engine
├── multi_document_agents.py      # Multi-document agents
├── multi_modal.py                # Multi-modal processing
└── evaluation.py                 # Evaluation framework
```

### Design Principles

1. **Mock-First Development**: Every component has a mock implementation for testing
2. **Configuration-Driven**: Behavior controlled through configuration objects
3. **Production-Ready**: Comprehensive error handling and logging
4. **Type Safety**: Full type annotations throughout
5. **Extensible**: Easy to add custom tools, metrics, and components

## Cookbook Implementations

This package implements all patterns from the Anthropic Cookbook LlamaIndex notebooks:

### 1. Basic RAG (`basic_rag.py`)
- Document loading and indexing
- Vector-based retrieval
- Context-aware response generation
- Performance monitoring

### 2. ReAct Agent (`react_agent.py`)
- Tool-based reasoning agents
- Calculator and RAG tools
- Step-by-step problem solving
- Conversation management

### 3. Router Query Engine (`router_query_engine.py`)
- Intelligent query routing
- Multiple specialized engines
- Summary vs. detail routing
- LLM-based selection

### 4. SubQuestion Query Engine (`subquestion_query_engine.py`)
- Complex query decomposition
- Multi-document reasoning
- Parallel sub-query processing
- Result synthesis

### 5. Multi-Document Agents (`multi_document_agents.py`)
- Document-specific agents
- Hierarchical agent architecture
- Automatic document selection
- Cross-document reasoning

### 6. Multi-Modal Processing (`multi_modal.py`)
- Image understanding with Claude
- Structured data extraction
- Document and chart analysis
- Multi-image processing

## Testing

### Run Mock Tests (No API Key Required)

```bash
# Run all tests with mock components
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_integration.py::TestBasicRAG -v
python -m pytest tests/test_integration.py::TestReActAgent -v
python -m pytest tests/test_integration.py::TestEvaluation -v
```

### Run Integration Tests

```bash
# Set API key for real component testing
export ANTHROPIC_API_KEY="your-key"

# Run comprehensive demo
python examples/comprehensive_demo.py --use-real

# Run specific examples
python examples/basic_rag_example.py
python examples/react_agent_example.py
```

## Performance and Costs

### Model Recommendations

| Use Case | Recommended Model | Notes |
|----------|------------------|--------|
| Development | Mock components | Free, fast iteration |
| Production RAG | Claude 3 Sonnet | Good balance of performance/cost |
| Complex reasoning | Claude 3 Opus | Best quality, higher cost |
| High-volume processing | Claude 3 Haiku | Fastest, most economical |

### Cost Estimation

```python
from llamaindex.core.anthropic_integration import AnthropicLLMIntegration

integration = AnthropicLLMIntegration(config)

# Estimate cost for a query
estimated_tokens = 1000
cost = integration.get_cost_estimate(estimated_tokens)
print(f"Estimated cost: ${cost:.4f}")

# Track actual usage
stats = integration.get_usage_stats()
print(f"Total cost so far: ${stats['total_cost']:.4f}")
```

## Contributing

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Add tests** for new functionality
4. **Ensure** all tests pass (`python -m pytest`)
5. **Submit** a pull request

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd llamaindex-anthropic

# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black isort

# Run tests
python -m pytest tests/ -v --cov=llamaindex

# Format code
black .
isort .
```

## Troubleshooting

### Common Issues

1. **API Key Errors**
   ```python
   # Ensure API key is set
   import os
   print(os.getenv('ANTHROPIC_API_KEY'))  # Should not be None
   ```

2. **Import Errors**
   ```bash
   # Install missing dependencies
   pip install -r requirements.txt
   ```

3. **Mock vs Real Components**
   ```python
   # Always specify mock usage explicitly
   config = LlamaIndexConfig(use_mock=True)  # For testing
   config = LlamaIndexConfig(use_mock=False) # For production
   ```

### Getting Help

- Check the [examples](examples/) directory for usage patterns
- Run the comprehensive demo: `python examples/comprehensive_demo.py`
- Review test cases in [tests](tests/) for expected behavior
- Check the [Anthropic Cookbook](https://github.com/anthropics/anthropic-cookbook) for additional patterns

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Anthropic** for Claude models and the comprehensive cookbook examples
- **LlamaIndex** for the foundational RAG and agent frameworks
- **HuggingFace** for embedding models and transformers
- The open-source community for inspiration and best practices