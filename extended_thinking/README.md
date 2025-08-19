# Extended Thinking - Advanced Reasoning for Claude

A production-ready implementation of Claude's extended thinking capabilities, providing transparent access to step-by-step reasoning, pattern-specific problem solving, and tool integration with comprehensive verification mechanisms.

## 🧠 Overview

Extended Thinking enhances Claude's reasoning capabilities by making the internal thought process visible and providing structured approaches to different types of problems. This implementation offers:

- **Chain-of-thought reasoning** with full transparency
- **Pattern-specific approaches** for mathematical, logical, creative, and analytical problems
- **Tool integration** with reasoning transparency
- **Step-by-step verification** and validation mechanisms
- **Comprehensive examples** and real-world scenarios

## 🚀 Features

### Core Capabilities
- **ExtendedThinking**: Core class for transparent reasoning processes
- **ThinkingPatterns**: Structured approaches for different problem types
- **ExtendedThinkingWithTools**: Tool integration with reasoning visibility
- **ReasoningUtils**: Utilities for validation, decomposition, and analysis

### Advanced Features
- Automatic problem type detection
- Multi-pattern comparison
- Reasoning quality validation
- Tool usage analysis
- Problem decomposition
- Performance metrics

## 📦 Installation

### Requirements
- Python 3.8+
- Anthropic API key
- Dependencies listed in `requirements.txt`

### Setup
```bash
# Clone or download the extended_thinking module
cd extended_thinking

# Install dependencies
pip install -r requirements.txt

# Set your API key
export ANTHROPIC_API_KEY="your-api-key-here"
```

## 🔧 Quick Start

### Basic Extended Thinking
```python
from extended_thinking import ExtendedThinking

# Initialize
thinking = ExtendedThinking()

# Solve a problem with transparent reasoning
result = thinking.think_and_respond(
    "Solve this puzzle: A bat and a ball cost $1.10 in total. "
    "The bat costs $1.00 more than the ball. How much does the ball cost?"
)

# Access reasoning process
print(f"Final Answer: {result.final_answer}")
print(f"Reasoning Steps: {len(result.reasoning_steps)}")
print(f"Confidence: {result.confidence_score}")

# View step-by-step reasoning
for step in result.reasoning_steps:
    print(f"Step {step['step']}: {step['summary']}")
```

### Pattern-Specific Reasoning
```python
from extended_thinking import ThinkingPatterns, ProblemType

patterns = ThinkingPatterns()

# Automatic pattern detection
problem = "Calculate the compound interest on $5000 at 8% for 10 years"
pattern_type = patterns.detect_problem_type(problem)
print(f"Detected pattern: {pattern_type.value}")

# Apply specific pattern
result = patterns.apply_pattern(
    problem, 
    problem_type=ProblemType.MATHEMATICAL
)

print(f"Mathematical reasoning: {result.final_answer}")
```

### Tool Integration
```python
from extended_thinking import ExtendedThinkingWithTools

tool_thinking = ExtendedThinkingWithTools()

# Register custom tools
def calculator(expression: str):
    return {"result": eval(expression), "expression": expression}

tool_thinking.register_tool("calculator", calculator)

# Define tool schema
tools = [{
    "name": "calculator",
    "description": "Perform calculations",
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Math expression"}
        },
        "required": ["expression"]
    }
}]

# Solve with tools
result = tool_thinking.think_and_use_tools(
    "If I invest $1000 at 7% annual interest, how much will I have after 5 years?",
    tools
)

print(f"Tool calls made: {len(result.tool_calls)}")
print(f"Final answer: {result.final_answer}")
```

### Problem Decomposition
```python
from extended_thinking import ReasoningUtils

utils = ReasoningUtils()

# Decompose complex problems
complex_problem = "Design a sustainable transportation system for a city of 2 million people"

decomposition = utils.decompose_problem(complex_problem)

print(f"Problem complexity: {decomposition.total_complexity.value}")
print(f"Estimated effort: {decomposition.estimated_total_effort}")

for step in decomposition.steps:
    print(f"Step {step.step_id}: {step.description}")
```

## 📋 Examples

### Mathematical Reasoning
```python
# Compound growth problem
problem = """
A startup's user base grows by 25% monthly for the first year, 
then 10% monthly thereafter. Starting with 1,000 users, 
how many users will they have after 24 months?
"""

result = patterns.apply_pattern(problem, ProblemType.MATHEMATICAL)
```

### Logical Analysis
```python
# Logic puzzle
puzzle = """
You have 12 identical-looking balls, one of which weighs differently. 
Using a balance scale, what's the minimum number of weighings to 
identify the different ball and determine if it's heavier or lighter?
"""

result = patterns.apply_pattern(puzzle, ProblemType.LOGICAL)
```

### Creative Problem Solving
```python
# Innovation challenge
challenge = """
Design an app that helps reduce food waste while connecting 
surplus food from restaurants to people in need. Consider 
technology, logistics, and social impact.
"""

result = patterns.apply_pattern(challenge, ProblemType.CREATIVE)
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
python -m pytest test_extended_thinking.py -v

# Run with coverage
python -m pytest test_extended_thinking.py --cov=extended_thinking

# Run specific test categories
python -m pytest test_extended_thinking.py::TestExtendedThinking -v
python -m pytest test_extended_thinking.py::TestThinkingPatterns -v
python -m pytest test_extended_thinking.py::TestExtendedThinkingWithTools -v
```

### Test Coverage
The test suite covers:
- Core reasoning functionality
- Pattern detection and application
- Tool integration and execution
- Validation and verification mechanisms
- Error handling and edge cases
- Integration between components

## 🎯 Interactive Demo

Run the interactive demonstration:

```bash
python demo.py
```

The demo includes:
- Basic extended thinking examples
- Pattern detection demonstrations
- Mathematical reasoning showcase
- Tool integration examples
- Complex multi-step analysis
- Pattern comparison
- Real-world scenarios

## 📊 Validation and Quality Assurance

### Reasoning Validation
```python
from extended_thinking import ReasoningUtils, ValidationLevel

utils = ReasoningUtils()

# Validate reasoning quality
validation = utils.validate_reasoning(result, ValidationLevel.COMPREHENSIVE)

print(f"Validation score: {validation.score}")
print(f"Passed: {validation.passed}")
print(f"Issues: {validation.issues}")
print(f"Recommendations: {validation.recommendations}")
```

### Performance Analysis
```python
# Analyze reasoning patterns across multiple results
analysis = utils.analyze_reasoning_patterns([result1, result2, result3])

print(f"Average processing time: {analysis['performance_metrics']['average_processing_time']}")
print(f"Average confidence: {analysis['performance_metrics']['average_confidence']}")
print(f"Common step types: {analysis['reasoning_patterns']['most_common_step_types']}")
```

## 🛠️ Advanced Usage

### Custom Patterns
```python
# Create custom reasoning patterns
class ScientificPattern:
    def analyze_problem(self, prompt):
        # Custom analysis logic
        return {"requires_hypothesis": True, "needs_evidence": True}
    
    def generate_instructions(self, analysis):
        return "Apply scientific method: hypothesis, prediction, testing, conclusion"
    
    def verify_result(self, result):
        # Custom verification
        return True, "Scientific reasoning verified"

# Register custom pattern
patterns.patterns[ProblemType.SCIENTIFIC] = ScientificPattern()
```

### Streaming Reasoning
```python
# Stream reasoning process in real-time
def on_thinking_chunk(chunk, block_type):
    print(f"Thinking: {chunk}", end="", flush=True)

def on_final_chunk(chunk, block_type):
    print(f"Answer: {chunk}", end="", flush=True)

result = thinking.stream_reasoning(
    "Complex problem...",
    on_thinking_chunk=on_thinking_chunk,
    on_final_chunk=on_final_chunk
)
```

### Configuration Validation
```python
# Validate configuration before use
validation = thinking.validate_configuration()

if not validation['valid']:
    print(f"Configuration issues: {validation['issues']}")
    print(f"Recommendations: {validation['recommendations']}")
```

## 📚 API Reference

### Classes

#### ExtendedThinking
Core class for transparent reasoning capabilities.

**Methods:**
- `think_and_respond(prompt, context=None, custom_instructions=None)` → ReasoningResult
- `stream_reasoning(prompt, on_thinking_chunk=None, on_final_chunk=None)` → ReasoningResult
- `validate_configuration()` → Dict[str, Any]

#### ThinkingPatterns
Pattern-specific reasoning approaches.

**Methods:**
- `detect_problem_type(prompt)` → ProblemType
- `apply_pattern(prompt, problem_type=None, custom_instructions=None)` → ReasoningResult
- `compare_patterns(prompt, patterns)` → Dict[ProblemType, ReasoningResult]
- `get_pattern_recommendations(prompt)` → Dict[str, Any]

#### ExtendedThinkingWithTools
Tool integration with reasoning transparency.

**Methods:**
- `register_tool(name, function, description=None)` → None
- `think_and_use_tools(prompt, tools, context=None, custom_instructions=None)` → ToolReasoningResult
- `analyze_tool_usage(result)` → Dict[str, Any]

#### ReasoningUtils
Utilities for validation and analysis.

**Methods:**
- `decompose_problem(problem, max_steps=10, target_complexity=MODERATE)` → ProblemDecomposition
- `validate_reasoning(result, validation_level=STANDARD)` → ValidationResult
- `analyze_reasoning_patterns(results)` → Dict[str, Any]
- `compare_reasoning_approaches(results)` → Dict[str, Any]

### Data Structures

#### ReasoningResult
Complete reasoning result with analysis.
- `final_answer`: str - The final answer
- `thinking_blocks`: List[ThinkingBlock] - Thinking process blocks
- `reasoning_steps`: List[Dict] - Step-by-step reasoning
- `confidence_score`: float - Overall confidence
- `verification_passed`: bool - Verification status
- `processing_time`: float - Time taken

#### ToolReasoningResult
Extended result for tool integration.
- Inherits from ReasoningResult
- `tool_calls`: List[ToolCall] - Tools that were called
- `tool_results`: List[ToolResult] - Tool execution results
- `tool_success_rate`: float - Success rate of tool calls

## 🔒 Security and Best Practices

### API Key Security
- Never hardcode API keys in source code
- Use environment variables or secure key management
- Rotate keys regularly

### Input Validation
- Validate all inputs before processing
- Sanitize prompts to prevent injection attacks
- Implement rate limiting for production use

### Error Handling
```python
try:
    result = thinking.think_and_respond(prompt)
except ValueError as e:
    print(f"Input validation error: {e}")
except anthropic.APIError as e:
    print(f"API error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

## 🐛 Troubleshooting

### Common Issues

**API Key Not Found**
```bash
export ANTHROPIC_API_KEY="your-api-key-here"
```

**Model Compatibility**
Ensure you're using Claude 3.7 Sonnet which supports extended thinking:
```python
thinking = ExtendedThinking(model="claude-3-7-sonnet-20250219")
```

**Thinking Budget Too Small**
Minimum thinking budget is 1024 tokens:
```python
thinking = ExtendedThinking(thinking_budget=2000)  # Recommended
```

**Token Limit Exceeded**
Monitor token usage and adjust budgets:
```python
# Check configuration
validation = thinking.validate_configuration()
if 'token usage may exceed context window' in validation['issues']:
    # Reduce thinking budget or max tokens
    thinking.thinking_budget = 1500
```

## 🤝 Contributing

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests
python -m pytest test_extended_thinking.py

# Code formatting
black extended_thinking/
flake8 extended_thinking/

# Type checking
mypy extended_thinking/
```

### Guidelines
1. Follow existing code style and patterns
2. Add comprehensive tests for new features
3. Update documentation for API changes
4. Validate with the demo script
5. Ensure backwards compatibility

## 📄 License

This implementation is part of the Anthropic Cookbook implementations and follows the same licensing terms.

## 🙏 Acknowledgments

Based on the Extended Thinking capabilities of Claude 3.7 Sonnet and the original Anthropic Cookbook notebooks. This production implementation extends the examples with comprehensive error handling, validation, and real-world applicability.

## 📞 Support

For issues related to:
- **Extended Thinking API**: Check Anthropic documentation
- **Implementation bugs**: Review test cases and error messages
- **Feature requests**: Consider contributing or opening discussions
- **Performance issues**: Check configuration validation and optimize settings

---

*Extended Thinking - Making AI reasoning transparent and verifiable.*