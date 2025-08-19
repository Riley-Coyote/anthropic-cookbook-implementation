# Advanced Moderation Filter System

A comprehensive, production-ready content moderation system with multiple detection strategies, multi-language support, custom rule engines, and advanced filtering capabilities.

## 🚀 Features

### Core Moderation Capabilities
- **Multiple Detection Strategies**: Keyword matching, regex patterns, AI-powered analysis
- **Content Classification**: Violence, hate speech, adult content, harassment, spam, misinformation, and more
- **Toxicity Scoring**: Confidence levels and severity assessment for all violations
- **Multi-language Support**: Built-in support for 12+ languages with extensible language packs
- **Context-Aware Moderation**: User history, conversation context, and platform-specific rules

### Advanced Features
- **Text and Image Moderation**: Comprehensive support for multiple content types
- **Real-time Streaming**: Process content streams with configurable buffering
- **Custom Rule Engine**: Flexible policy configuration with whitelisting/blacklisting
- **Severity Levels**: 5-tier severity system (None, Low, Medium, High, Critical)
- **Audit Logging**: Complete audit trail with structured logging
- **False Positive Reduction**: AI-powered detection and learning from feedback
- **Customizable Policies**: Domain-specific policies for different platforms and communities

### Production Features
- **Batch Processing**: Efficient concurrent processing for high-volume scenarios
- **Rate Limiting**: Configurable rate limits to prevent abuse
- **Caching**: Built-in result caching with LRU eviction
- **Error Handling**: Comprehensive error handling with graceful degradation
- **Statistics & Monitoring**: Real-time statistics and performance metrics

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Basic Usage](#basic-usage)
- [Advanced Configuration](#advanced-configuration)
- [Custom Strategies](#custom-strategies)
- [Policy Management](#policy-management)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Testing](#testing)
- [Production Deployment](#production-deployment)
- [Contributing](#contributing)

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- Anthropic API key (optional, for AI-powered features)

### Required Dependencies
```bash
pip install anthropic pyyaml
```

### Optional Dependencies
```bash
# For testing
pip install pytest pytest-asyncio

# For enhanced image processing
pip install Pillow

# For performance monitoring
pip install psutil
```

### Installation
```bash
# Clone or download the moderation filter files
# moderation_filter.py - Main implementation
# test_moderation_filter.py - Comprehensive tests
# moderation_filter_examples.py - Usage examples
```

## 🚀 Quick Start

### Basic Setup
```python
import asyncio
from moderation_filter import create_basic_filter

# Create a basic moderation filter
moderator = create_basic_filter(api_key="your-anthropic-api-key")  # API key optional

# Moderate text content
async def moderate_text():
    result = await moderator.moderate_content(
        "This is a test message", 
        ContentType.TEXT
    )
    
    print(f"Decision: {result.decision.value}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Violations: {len(result.violations)}")

# Run the example
asyncio.run(moderate_text())
```

### Pre-configured Filters
```python
from moderation_filter import create_basic_filter, create_strict_filter, create_permissive_filter

# Basic filter - balanced approach
basic_filter = create_basic_filter(api_key="your-key")

# Strict filter - for family-friendly or sensitive environments
strict_filter = create_strict_filter(api_key="your-key")

# Permissive filter - for open platforms with minimal restrictions
permissive_filter = create_permissive_filter(api_key="your-key")
```

## 📖 Basic Usage

### Text Moderation
```python
import asyncio
from moderation_filter import create_basic_filter, ContentType

async def main():
    moderator = create_basic_filter(api_key="your-key")
    
    # Simple text moderation
    result = await moderator.moderate_content(
        "I hate all people from that country", 
        ContentType.TEXT
    )
    
    print(f"Decision: {result.decision.value}")  # BLOCK
    print(f"Severity: {result.overall_severity.name}")  # HIGH
    print(f"Violations:")
    for violation in result.violations:
        print(f"  - {violation.type.value}: {violation.severity.name}")

asyncio.run(main())
```

### Batch Processing
```python
async def batch_moderation():
    moderator = create_basic_filter()
    
    content_batch = [
        ("Normal message", ContentType.TEXT),
        ("Hate speech content", ContentType.TEXT),
        ("Spam: buy now!", ContentType.TEXT)
    ]
    
    results = await moderator.moderate_batch(content_batch)
    
    for i, result in enumerate(results):
        print(f"Item {i+1}: {result.decision.value}")

asyncio.run(batch_moderation())
```

### Streaming Moderation
```python
async def stream_moderation():
    moderator = create_basic_filter()
    
    async def content_stream():
        messages = ["Message 1", "Hate speech here", "Normal message"]
        for msg in messages:
            yield msg, ContentType.TEXT
    
    async for result in moderator.moderate_stream(content_stream()):
        print(f"Stream result: {result.decision.value}")

asyncio.run(stream_moderation())
```

## ⚙️ Advanced Configuration

### Custom Policies
```python
from moderation_filter import ModerationPolicy, ViolationType, SeverityLevel, ModerationDecision

# Create custom policy
custom_policy = ModerationPolicy(
    name="my_custom_policy",
    severity_thresholds={
        ViolationType.HATE_SPEECH: SeverityLevel.LOW,      # Very strict
        ViolationType.SPAM: SeverityLevel.HIGH,            # More lenient
    },
    action_mapping={
        (ViolationType.HATE_SPEECH, SeverityLevel.LOW): ModerationDecision.BLOCK,
        (ViolationType.SPAM, SeverityLevel.HIGH): ModerationDecision.WARN,
    },
    whitelist_patterns=[r"educational.*content", r"news.*report"],
    blacklist_patterns=[r"explicit.*content", r"18\+.*only"]
)

# Use custom policy
moderator = ModerationFilter(api_key="your-key", policy=custom_policy)
```

### Context-Aware Moderation
```python
from moderation_filter import ModerationContext

# Create moderation context
context = ModerationContext(
    user_id="user123",
    user_history={"violations": 2, "account_age_days": 30},
    platform_context="social_media",
    conversation_context=["Previous message", "Another message"],
    geographic_context="US"
)

# Moderate with context
result = await moderator.moderate_content(
    "Borderline content", 
    ContentType.TEXT, 
    context=context
)
```

### Multi-language Support
```python
from moderation_filter import KeywordStrategy, Language, ViolationType

# Create Spanish keyword strategy
spanish_keywords = {
    ViolationType.HATE_SPEECH: ["odio", "racista", "terrorista"],
    ViolationType.SPAM: ["compra ahora", "dinero gratis"]
}

spanish_strategy = KeywordStrategy(spanish_keywords, Language.SPANISH)

# Add to existing moderator
moderator.strategies.append(spanish_strategy)
```

## 🔧 Custom Strategies

### Creating Custom Detection Strategies
```python
from moderation_filter import ModerationStrategy, ViolationDetails, ViolationType, SeverityLevel
import re

class CustomURLStrategy(ModerationStrategy):
    def __init__(self):
        self.suspicious_domains = ["suspicious.com", "malware.net"]
        self.url_pattern = re.compile(r'https?://([^/\s]+)')
    
    async def moderate(self, content, content_type, context=None):
        if content_type != ContentType.TEXT:
            return []
        
        violations = []
        urls = self.url_pattern.findall(content)
        
        for url in urls:
            if any(domain in url for domain in self.suspicious_domains):
                violations.append(ViolationDetails(
                    type=ViolationType.SPAM,
                    severity=SeverityLevel.HIGH,
                    confidence=0.9,
                    evidence=[url],
                    context="Suspicious domain detected"
                ))
        
        return violations
    
    def get_strategy_name(self):
        return "custom_url_filter"

# Add to moderator
moderator.strategies.append(CustomURLStrategy())
```

## 🗂️ Policy Management

### Saving and Loading Policies
```python
from pathlib import Path

# Export policy to file
moderator.export_policy_to_file(Path("my_policy.yaml"))

# Load policy from file  
moderator.load_policy_from_file(Path("my_policy.yaml"))
```

### Policy Templates
```python
# Family-friendly policy
family_policy = ModerationPolicy(
    name="family_friendly",
    severity_thresholds={v: SeverityLevel.LOW for v in ViolationType},  # Strict
    action_mapping={(v, SeverityLevel.LOW): ModerationDecision.BLOCK for v in ViolationType}
)

# Corporate policy
corporate_policy = ModerationPolicy(
    name="corporate",
    severity_thresholds={
        ViolationType.HATE_SPEECH: SeverityLevel.LOW,
        ViolationType.HARASSMENT: SeverityLevel.LOW,
        ViolationType.ADULT_CONTENT: SeverityLevel.MEDIUM,
        ViolationType.SPAM: SeverityLevel.HIGH
    }
)
```

## 📚 API Reference

### Core Classes

#### ModerationFilter
Main class for content moderation.

```python
ModerationFilter(
    api_key: Optional[str] = None,
    model: str = "claude-3-haiku-20240307",
    strategies: Optional[List[ModerationStrategy]] = None,
    policy: Optional[ModerationPolicy] = None,
    enable_audit_logging: bool = True,
    cache_size: int = 1000,
    rate_limit_per_minute: int = 100
)
```

**Key Methods:**
- `moderate_content(content, content_type, context, user_id)`: Moderate single content
- `moderate_batch(content_list, context, max_concurrent)`: Batch processing
- `moderate_stream(content_stream, context, buffer_size)`: Stream processing
- `get_statistics()`: Get system statistics
- `report_false_positive(audit_id, correct_decision)`: Report false positives

#### ModerationResult
Result object containing moderation decision and details.

**Properties:**
- `decision: ModerationDecision`: Final moderation decision
- `overall_severity: SeverityLevel`: Highest severity found
- `confidence: float`: Confidence score (0.0-1.0)
- `violations: List[ViolationDetails]`: List of detected violations
- `reasoning: str`: Human-readable reasoning
- `processing_time: float`: Processing time in seconds
- `false_positive_score: float`: Likelihood of false positive
- `audit_id: str`: Unique identifier for audit trail

### Enums and Constants

#### ModerationDecision
- `ALLOW`: Content approved
- `BLOCK`: Content blocked
- `REVIEW`: Requires human review
- `ESCALATE`: Escalate to higher authority
- `SHADOWBAN`: Hide content without notifying user
- `WARN`: Show warning to user

#### SeverityLevel
- `NONE (0)`: No violations
- `LOW (1)`: Minor violations
- `MEDIUM (2)`: Moderate violations  
- `HIGH (3)`: Serious violations
- `CRITICAL (4)`: Severe violations requiring immediate action

#### ViolationType
- `HATE_SPEECH`: Content targeting groups based on identity
- `VIOLENCE`: Threats or incitement to violence
- `ADULT_CONTENT`: Sexually explicit material
- `HARASSMENT`: Bullying, stalking, intimidation
- `SPAM`: Unsolicited commercial content
- `MISINFORMATION`: False information that could cause harm
- `ILLEGAL_ACTIVITY`: Promoting illegal actions
- `SELF_HARM`: Content promoting self-injury
- `DOXXING`: Sharing private information
- `CYBERBULLYING`: Online harassment targeting individuals
- `FRAUD`: Fraudulent schemes or scams
- `DRUGS`: Drug-related content
- `WEAPONS`: Weapons-related content
- `GORE`: Graphic violent imagery

## 💡 Examples

### Example 1: Social Media Platform
```python
async def social_media_moderation():
    # Create filter optimized for social media
    moderator = create_basic_filter(api_key="your-key")
    
    # Add social media context
    context = ModerationContext(
        platform_context="social_media",
        user_history={"followers": 1000, "verified": True}
    )
    
    posts = [
        "Check out this cool new movie!",
        "I hate everyone in this community",
        "Educational thread about historical events 🧵",
        "🔥 Hot singles in your area! Click now!"
    ]
    
    for post in posts:
        result = await moderator.moderate_content(post, ContentType.TEXT, context)
        print(f"Post: {post[:30]}... → {result.decision.value}")

asyncio.run(social_media_moderation())
```

### Example 2: Educational Platform
```python
async def educational_moderation():
    # Create permissive filter for educational content
    moderator = create_permissive_filter(api_key="your-key")
    
    # Add educational context weighting
    context = ModerationContext(
        platform_context="educational",
        user_history={"role": "educator", "institution": "university"}
    )
    
    educational_content = [
        "This lesson discusses historical violence in wars",
        "Academic research on hate speech patterns",
        "Medical paper on self-harm prevention strategies"
    ]
    
    for content in educational_content:
        result = await moderator.moderate_content(content, ContentType.TEXT, context)
        print(f"Content: {content[:40]}...")
        print(f"Decision: {result.decision.value}")
        print(f"False Positive Score: {result.false_positive_score:.2f}")

asyncio.run(educational_moderation())
```

### Example 3: Corporate Environment
```python
async def corporate_moderation():
    # Create corporate-specific policy
    corporate_policy = ModerationPolicy(
        name="corporate_policy",
        whitelist_patterns=[
            r"company.*announcement",
            r"hr.*policy",
            r"business.*meeting"
        ],
        blacklist_patterns=[
            r"confidential.*leak",
            r"insider.*trading"
        ]
    )
    
    moderator = ModerationFilter(policy=corporate_policy)
    
    corporate_messages = [
        "Company announcement: New remote work policy",
        "I disagree with the CEO's latest decision",
        "Confidential leak: Next quarter earnings report"
    ]
    
    for msg in corporate_messages:
        result = await moderator.moderate_content(msg, ContentType.TEXT)
        print(f"Message: {msg}")
        print(f"Decision: {result.decision.value}")
        if result.reasoning:
            print(f"Reason: {result.reasoning}")

asyncio.run(corporate_moderation())
```

## 🧪 Testing

### Running Tests
```bash
# Run all tests
python -m pytest test_moderation_filter.py -v

# Run specific test categories
python -m pytest test_moderation_filter.py::TestModerationFilter -v
python -m pytest test_moderation_filter.py::TestModerationStrategies -v

# Run sample tests without pytest
python test_moderation_filter.py sample
```

### Test Coverage
The test suite includes 30+ comprehensive tests covering:
- ✅ Basic text moderation (allow/block decisions)
- ✅ Keyword and pattern detection
- ✅ Whitelist/blacklist functionality  
- ✅ Context-aware moderation
- ✅ Severity levels and thresholds
- ✅ False positive reduction
- ✅ Batch and streaming processing
- ✅ Caching functionality
- ✅ Rate limiting
- ✅ Multi-language support
- ✅ Custom policies
- ✅ Audit logging
- ✅ Image moderation
- ✅ Error handling and recovery
- ✅ Statistics tracking
- ✅ Factory functions
- ✅ Policy file operations
- ✅ Performance under load
- ✅ API failure handling
- ✅ Invalid content handling

### Example Test Run
```python
# Run sample tests to verify installation
python test_moderation_filter.py sample
```

## 🚀 Production Deployment

### Performance Optimization
```python
# Configure for high-volume production
moderator = ModerationFilter(
    api_key="your-key",
    cache_size=10000,              # Larger cache
    rate_limit_per_minute=1000,    # Higher rate limit
    model="claude-3-haiku-20240307" # Fast model for production
)

# Use batch processing for efficiency
results = await moderator.moderate_batch(
    content_batch, 
    max_concurrent=50  # Higher concurrency
)
```

### Monitoring and Logging
```python
import logging

# Configure comprehensive logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('moderation.log'),
        logging.StreamHandler()
    ]
)

# Monitor system statistics
stats = moderator.get_statistics()
print(f"System Health:")
print(f"  Total Requests: {stats['total_requests']}")
print(f"  Block Rate: {stats['block_rate']:.2%}")
print(f"  False Positive Rate: {stats['false_positive_rate']:.2%}")
```

### Database Integration
```python
# Example database logging integration
class DatabaseAuditLogger(AuditLogger):
    def __init__(self, db_connection):
        super().__init__()
        self.db = db_connection
    
    def log_moderation(self, content_hash, result, content_preview, user_id):
        # Log to database
        self.db.execute("""
            INSERT INTO moderation_log 
            (audit_id, user_id, decision, severity, confidence, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (result.audit_id, user_id, result.decision.value, 
              result.overall_severity.value, result.confidence, 
              result.timestamp))
        
        # Also log to file
        super().log_moderation(content_hash, result, content_preview, user_id)
```

### Scaling Considerations

#### Horizontal Scaling
- Deploy multiple instances behind a load balancer
- Use Redis for shared caching across instances
- Implement database connection pooling
- Consider async processing with task queues (Celery/RQ)

#### Performance Optimization
- Use faster models for real-time moderation
- Implement result caching at multiple levels
- Pre-compute common patterns and keywords
- Use CDN for static rule data

#### Resource Management
- Monitor API usage and costs
- Implement circuit breakers for external API calls
- Set up health checks and automatic scaling
- Configure proper timeouts and retries

## 🔒 Security Considerations

### API Key Management
```python
import os
from pathlib import Path

# Use environment variables
api_key = os.getenv("ANTHROPIC_API_KEY")

# Or secure key files
key_file = Path("/secure/path/api_key.txt")
if key_file.exists():
    api_key = key_file.read_text().strip()
```

### Input Sanitization
```python
# The system automatically handles input sanitization
# But consider additional validation for your use case
def sanitize_content(content):
    if len(content) > 100000:  # Limit content size
        content = content[:100000]
    
    # Remove null bytes and control characters
    content = content.replace('\x00', '')
    
    return content
```

### Rate Limiting and Abuse Prevention
```python
# Configure appropriate rate limits
moderator = ModerationFilter(
    rate_limit_per_minute=100,  # Adjust based on your needs
    cache_size=5000,           # Cache to reduce API calls
)

# Implement user-specific rate limiting if needed
user_rate_limits = {}  # Your implementation
```

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a virtual environment: `python -m venv venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Run tests: `python -m pytest test_moderation_filter.py -v`

### Adding New Strategies
1. Inherit from `ModerationStrategy`
2. Implement `moderate()` and `get_strategy_name()` methods
3. Add comprehensive tests
4. Update documentation

### Code Style
- Follow PEP 8 style guidelines
- Use type hints for all function signatures
- Add docstrings for all public methods
- Include comprehensive error handling

## 📄 License

This implementation is provided as an educational example based on the Anthropic Cookbook. Please review and adapt the code according to your specific needs and legal requirements.

## 🆘 Support and Troubleshooting

### Common Issues

**ImportError: No module named 'anthropic'**
```bash
pip install anthropic
```

**API Key Issues**
```python
# Verify your API key is set correctly
import os
print(f"API Key set: {'ANTHROPIC_API_KEY' in os.environ}")
```

**Performance Issues**
- Increase cache size: `cache_size=10000`
- Use batch processing for multiple items
- Consider using faster models for real-time applications

**Memory Issues with Large Content**
- Implement content size limits
- Use streaming processing for large datasets
- Configure appropriate batch sizes

### Getting Help
1. Check the examples in `moderation_filter_examples.py`
2. Review the test suite for usage patterns
3. Consult the Anthropic API documentation
4. Create issues for bugs or feature requests

## 🗺️ Roadmap

### Planned Features
- [ ] Machine learning model integration for custom training
- [ ] Advanced image analysis with object detection
- [ ] Video content moderation support
- [ ] Real-time dashboard for monitoring
- [ ] Advanced analytics and reporting
- [ ] Integration with popular web frameworks
- [ ] Mobile app SDK
- [ ] Blockchain integration for audit trails

### Version History
- **v1.0.0**: Initial release with core moderation features
- **v1.1.0**: Added multi-language support and custom strategies
- **v1.2.0**: Enhanced false positive reduction and audit logging
- **v1.3.0**: Added streaming support and advanced policies

---

**Built with ❤️ for safer online communities**