# Anthropic Cookbook Misc Implementations

This directory contains production-ready implementations of the miscellaneous notebooks from the Anthropic Cookbook. Each implementation is designed for real-world usage with comprehensive error handling, testing capabilities, and performance optimizations.

## 📁 Implementations Overview

### 1. Content Moderation (`content_moderation.py`)
A comprehensive content moderation system using Claude for text classification.

**Key Features:**
- Customizable moderation guidelines
- Chain-of-thought reasoning
- Multiple classification categories (ALLOW, BLOCK, REVIEW, ESCALATE)
- Confidence scoring
- Batch processing capabilities
- Comprehensive logging and error handling

**Usage:**
```python
from content_moderation import ContentModerator, create_custom_guidelines

moderator = ContentModerator(api_key="your-api-key")
result = moderator.moderate_content("This is some text to moderate")
print(f"Decision: {result.decision.value}, Confidence: {result.confidence}")
```

### 2. Test Case Generator (`test_case_generator.py`)
Automated test case generation for prompt templates with variable extraction.

**Key Features:**
- Automatic variable extraction from templates
- Realistic test case generation
- Support for example-guided generation
- Template filling and testing
- Export capabilities

**Usage:**
```python
from test_case_generator import TestCaseGenerator

generator = TestCaseGenerator(api_key="your-api-key")
template = "You are a {{ROLE}} helping with {{TASK}}"
test_cases = generator.generate_test_cases(template, num_cases=5)
```

### 3. SQL Query Generator (`sql_query_generator.py`)
Natural language to SQL query conversion with schema validation.

**Key Features:**
- Multi-database support (SQLite, PostgreSQL, MySQL, SQL Server)
- Schema-aware query generation
- Query safety validation
- Execution and testing capabilities
- Confidence scoring and explanations

**Usage:**
```python
from sql_query_generator import SQLQueryGenerator, create_sample_schema

generator = SQLQueryGenerator(api_key="your-api-key")
schema = create_sample_schema()
result = generator.generate_query("Show me all employees in Engineering", schema)
```

### 4. Illustrated Responses (`illustrated_responses.py`)
Text responses enhanced with AI-generated illustrations.

**Key Features:**
- Multiple image generation providers (Stability AI, OpenAI DALL-E)
- Intelligent image prompt extraction
- Async image generation
- Image prompt optimization guidelines
- Comprehensive error handling

**Usage:**
```python
from illustrated_responses import IllustratedResponseGenerator
import asyncio

generator = IllustratedResponseGenerator(
    anthropic_api_key="your-anthropic-key",
    image_generators={ImageProvider.STABILITY_AI: stability_generator}
)

response = await generator.generate_illustrated_response(
    "Explain how photosynthesis works"
)
```

### 5. Web Page Reader (`web_page_reader.py`)
Web page content extraction and intelligent summarization.

**Key Features:**
- Async web scraping with proper headers
- Intelligent content extraction and cleaning
- Multiple summarization types
- Metadata extraction
- Batch processing capabilities
- Error handling and retries

**Usage:**
```python
from web_page_reader import WebPageReader
import asyncio

reader = WebPageReader(anthropic_api_key="your-api-key")
summary = await reader.read_and_summarize(
    "https://example.com/article",
    summary_type="comprehensive"
)
```

### 6. Citation Manager (`citation_manager.py`)
Advanced citation management using Claude's citation capabilities.

**Key Features:**
- Multiple document types (text, PDF, custom content)
- Automatic citation extraction and formatting
- Citation verification and validation
- Academic formatting support
- Export capabilities (JSON, CSV)

**Usage:**
```python
from citation_manager import CitationManager, create_text_document

manager = CitationManager(api_key="your-api-key")
documents = [create_text_document("Policy", "Return items within 30 days...")]
response = manager.query_documents("What is the return policy?", documents)
```

### 7. Multiple Choice QA (`multiple_choice_qa.py`)
Comprehensive multiple choice question answering system.

**Key Features:**
- Question generation from context
- Long-context QA with positioning strategies
- Scratchpad reasoning
- Performance analysis
- Batch processing

**Usage:**
```python
from multiple_choice_qa import MultipleChoiceQASystem, create_sample_question

qa_system = MultipleChoiceQASystem(api_key="your-api-key")
question = create_sample_question()
result = qa_system.answer_question(question, use_scratchpad=True)
```

### 8. Metaprompt System (`metaprompt_system.py`)
Automated prompt template generation from task descriptions.

**Key Features:**
- Automatic prompt template generation
- Built-in examples for few-shot learning
- Variable extraction and management
- Template testing and validation
- Optimization capabilities

**Usage:**
```python
from metaprompt_system import MetapromptSystem

system = MetapromptSystem(api_key="your-api-key")
prompt = system.generate_prompt("Draft an email responding to customer complaints")
```

### 9. Extended Token Sampler (`extended_token_sampler.py`)
System for generating responses beyond max token limits.

**Key Features:**
- Automatic continuation when hitting token limits
- Smart continuation prompt generation
- Text coherence preservation
- Progress tracking and monitoring
- Natural completion detection

**Usage:**
```python
from extended_token_sampler import ExtendedTokenSampler

sampler = ExtendedTokenSampler(api_key="your-api-key")
response = sampler.generate_extended_response(
    "Write a comprehensive analysis of AI development",
    max_continuations=5
)
```

### 10. Speculative Caching (`speculative_caching.py`)
Performance optimization through speculative prompt caching.

**Key Features:**
- Automatic cache warming during user input
- Performance monitoring and analytics
- TTL-based cache management
- Typing simulation scenarios
- Comprehensive statistics tracking

**Usage:**
```python
from speculative_caching import SpeculativeCachingSystem
import asyncio

system = SpeculativeCachingSystem(api_key="your-api-key")
content = CacheableContent("Large document content...")
cache_key = await system.start_speculative_warmup(content)
response = await system.query_with_cache(content, "What is this about?")
```

## 🛠️ Installation

1. Install Python 3.8 or higher
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Set up your API keys:
   - Anthropic API key for Claude
   - Optional: Stability AI API key for image generation
   - Optional: OpenAI API key for DALL-E

## 📋 Requirements

See `requirements.txt` for the complete list of dependencies. Key requirements include:

- `anthropic` - Anthropic Claude API client
- `aiohttp` - Async HTTP client
- `beautifulsoup4` - Web scraping
- `pillow` - Image processing
- `chardet` - Character encoding detection
- `numpy` - Numerical operations
- `pandas` - Data manipulation (optional)

## 🔧 Configuration

Each system can be configured with:

- **API Keys**: Set via constructor parameters or environment variables
- **Model Selection**: Choose appropriate Claude models for your use case
- **Retry Logic**: Configurable retry attempts and backoff strategies
- **Logging**: Comprehensive logging with configurable levels
- **Timeouts**: Customizable timeout values for API calls

## 🧪 Testing

Each implementation includes example usage and basic testing:

```bash
# Test individual components
python content_moderation.py
python sql_query_generator.py
python metaprompt_system.py

# For async components
python -m asyncio illustrated_responses.main
python -m asyncio web_page_reader.main
python -m asyncio speculative_caching.main
```

## 📊 Performance Considerations

- **Rate Limiting**: All implementations respect API rate limits
- **Caching**: Speculative caching system optimizes response times
- **Batch Processing**: Support for processing multiple items efficiently
- **Error Handling**: Comprehensive error handling with graceful degradation
- **Memory Management**: Efficient memory usage for large documents

## 🔒 Security Notes

- **Input Validation**: All user inputs are validated and sanitized
- **API Key Security**: Store API keys securely, never in code
- **Content Filtering**: Built-in content moderation capabilities
- **SQL Injection Prevention**: Query validation in SQL generator
- **Web Scraping Ethics**: Respectful web scraping with proper headers

## 📖 Examples

Each implementation file contains comprehensive examples demonstrating:

- Basic usage patterns
- Advanced configuration options
- Error handling scenarios
- Performance optimization techniques
- Integration with other systems

## 🤝 Contributing

These implementations are designed to be:

- **Modular**: Easy to integrate into existing systems
- **Extensible**: Simple to add new features and capabilities
- **Maintainable**: Well-documented with clear code structure
- **Production-Ready**: Comprehensive error handling and logging

## 📄 License

These implementations are provided as educational examples based on the Anthropic Cookbook. Please refer to the original cookbook license and Anthropic's terms of service for usage guidelines.

## 🔗 Related Resources

- [Anthropic Cookbook](https://github.com/anthropics/anthropic-cookbook)
- [Claude API Documentation](https://docs.anthropic.com/)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)

## 💬 Support

For questions about these implementations:

1. Check the example usage in each file
2. Review the comprehensive error handling and logging
3. Refer to the original Anthropic Cookbook notebooks
4. Consult the Anthropic API documentation

Each implementation is designed to be self-contained and production-ready, with extensive documentation and examples to guide usage.