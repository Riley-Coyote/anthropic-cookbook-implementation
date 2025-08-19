"""
Advanced Moderation Filter System
================================

A comprehensive production-ready content moderation system with multiple detection strategies,
multi-language support, custom rule engines, and advanced filtering capabilities.

Features:
- Multiple detection strategies (keyword, pattern, ML-based, AI-based)
- Content classification for violence, hate speech, adult content, etc.
- Toxicity scoring with confidence levels
- Multi-language support
- Custom rule engine with whitelisting/blacklisting
- Context-aware moderation
- Text and image content moderation
- Real-time streaming moderation
- Audit logging and reporting
- False positive reduction
- Customizable policies
"""

import asyncio
import base64
import datetime
import hashlib
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union, AsyncGenerator, Callable
from urllib.parse import urlparse

import yaml
from anthropic import Anthropic


class ContentType(Enum):
    """Types of content that can be moderated"""
    TEXT = "text"
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    URL = "url"
    MIXED = "mixed"


class SeverityLevel(Enum):
    """Severity levels for content violations"""
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class ModerationDecision(Enum):
    """Moderation decision types"""
    ALLOW = "allow"
    BLOCK = "block"
    REVIEW = "review"
    ESCALATE = "escalate"
    SHADOWBAN = "shadowban"
    WARN = "warn"


class ViolationType(Enum):
    """Types of content violations"""
    HATE_SPEECH = "hate_speech"
    VIOLENCE = "violence"
    ADULT_CONTENT = "adult_content"
    HARASSMENT = "harassment"
    SPAM = "spam"
    MISINFORMATION = "misinformation"
    ILLEGAL_ACTIVITY = "illegal_activity"
    SELF_HARM = "self_harm"
    DOXXING = "doxxing"
    COPYRIGHT = "copyright"
    FRAUD = "fraud"
    CYBERBULLYING = "cyberbullying"
    DRUGS = "drugs"
    WEAPONS = "weapons"
    GORE = "gore"


class Language(Enum):
    """Supported languages"""
    ENGLISH = "en"
    SPANISH = "es"
    FRENCH = "fr"
    GERMAN = "de"
    ITALIAN = "it"
    PORTUGUESE = "pt"
    RUSSIAN = "ru"
    CHINESE = "zh"
    JAPANESE = "ja"
    KOREAN = "ko"
    ARABIC = "ar"
    HINDI = "hi"


@dataclass
class ViolationDetails:
    """Details about a specific violation"""
    type: ViolationType
    severity: SeverityLevel
    confidence: float
    evidence: List[str] = field(default_factory=list)
    context: Optional[str] = None
    location: Optional[Dict[str, Any]] = None  # For image/video coordinates


@dataclass
class ModerationResult:
    """Comprehensive result of content moderation"""
    decision: ModerationDecision
    overall_severity: SeverityLevel
    confidence: float
    violations: List[ViolationDetails] = field(default_factory=list)
    reasoning: Optional[str] = None
    processing_time: float = 0.0
    content_hash: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    audit_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.utcnow)
    false_positive_score: float = 0.0
    context_factors: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModerationContext:
    """Context information for moderation"""
    user_id: Optional[str] = None
    user_history: Optional[Dict[str, Any]] = None
    platform_context: Optional[str] = None
    conversation_context: Optional[List[str]] = None
    temporal_context: Optional[Dict[str, Any]] = None
    geographic_context: Optional[str] = None
    community_standards: Optional[Dict[str, Any]] = None


@dataclass
class ModerationPolicy:
    """Configurable moderation policy"""
    name: str
    severity_thresholds: Dict[ViolationType, SeverityLevel]
    action_mapping: Dict[Tuple[ViolationType, SeverityLevel], ModerationDecision]
    whitelist_patterns: List[str] = field(default_factory=list)
    blacklist_patterns: List[str] = field(default_factory=list)
    custom_rules: List[Dict[str, Any]] = field(default_factory=list)
    language_specific_rules: Dict[Language, Dict[str, Any]] = field(default_factory=dict)
    context_weights: Dict[str, float] = field(default_factory=dict)
    false_positive_reduction: bool = True


class ModerationStrategy(ABC):
    """Abstract base class for moderation strategies"""
    
    @abstractmethod
    async def moderate(self, content: str, content_type: ContentType, 
                      context: Optional[ModerationContext] = None) -> List[ViolationDetails]:
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        pass


class KeywordStrategy(ModerationStrategy):
    """Keyword-based moderation strategy"""
    
    def __init__(self, keyword_lists: Dict[ViolationType, List[str]], 
                 language: Language = Language.ENGLISH):
        self.keyword_lists = keyword_lists
        self.language = language
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for efficient matching"""
        self.patterns = {}
        for violation_type, keywords in self.keyword_lists.items():
            # Create word boundary patterns to avoid partial matches
            patterns = [r'\b' + re.escape(keyword.lower()) + r'\b' for keyword in keywords]
            self.patterns[violation_type] = re.compile('|'.join(patterns), re.IGNORECASE)
    
    async def moderate(self, content: str, content_type: ContentType, 
                      context: Optional[ModerationContext] = None) -> List[ViolationDetails]:
        if content_type != ContentType.TEXT:
            return []
        
        violations = []
        content_lower = content.lower()
        
        for violation_type, pattern in self.patterns.items():
            matches = pattern.findall(content_lower)
            if matches:
                # Calculate confidence based on match count and context
                confidence = min(0.9, 0.3 + (len(matches) * 0.2))
                severity = self._calculate_severity(violation_type, len(matches))
                
                violations.append(ViolationDetails(
                    type=violation_type,
                    severity=severity,
                    confidence=confidence,
                    evidence=matches[:5],  # Limit evidence to first 5 matches
                    context=f"Found {len(matches)} keyword matches"
                ))
        
        return violations
    
    def _calculate_severity(self, violation_type: ViolationType, match_count: int) -> SeverityLevel:
        """Calculate severity based on violation type and match count"""
        base_severity = {
            ViolationType.HATE_SPEECH: SeverityLevel.HIGH,
            ViolationType.VIOLENCE: SeverityLevel.HIGH,
            ViolationType.SELF_HARM: SeverityLevel.CRITICAL,
            ViolationType.HARASSMENT: SeverityLevel.MEDIUM,
            ViolationType.SPAM: SeverityLevel.LOW,
        }.get(violation_type, SeverityLevel.MEDIUM)
        
        # Increase severity based on frequency
        if match_count >= 3:
            return min(SeverityLevel.CRITICAL, SeverityLevel(base_severity.value + 1))
        return base_severity
    
    def get_strategy_name(self) -> str:
        return f"keyword_{self.language.value}"


class PatternStrategy(ModerationStrategy):
    """Regex pattern-based moderation strategy"""
    
    def __init__(self, pattern_rules: Dict[ViolationType, List[Dict[str, Any]]]):
        self.pattern_rules = pattern_rules
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns with their associated metadata"""
        self.compiled_patterns = {}
        for violation_type, rules in self.pattern_rules.items():
            compiled_rules = []
            for rule in rules:
                pattern = re.compile(rule['pattern'], rule.get('flags', re.IGNORECASE))
                compiled_rules.append({
                    'pattern': pattern,
                    'severity': SeverityLevel(rule.get('severity', 2)),
                    'confidence': rule.get('confidence', 0.7),
                    'description': rule.get('description', '')
                })
            self.compiled_patterns[violation_type] = compiled_rules
    
    async def moderate(self, content: str, content_type: ContentType, 
                      context: Optional[ModerationContext] = None) -> List[ViolationDetails]:
        if content_type != ContentType.TEXT:
            return []
        
        violations = []
        
        for violation_type, rules in self.compiled_patterns.items():
            for rule in rules:
                matches = rule['pattern'].finditer(content)
                match_list = list(matches)
                
                if match_list:
                    evidence = [match.group() for match in match_list[:3]]
                    violations.append(ViolationDetails(
                        type=violation_type,
                        severity=rule['severity'],
                        confidence=rule['confidence'],
                        evidence=evidence,
                        context=rule['description']
                    ))
        
        return violations
    
    def get_strategy_name(self) -> str:
        return "pattern_matching"


class AIStrategy(ModerationStrategy):
    """AI-powered moderation strategy using Claude"""
    
    def __init__(self, client: Anthropic, model: str = "claude-3-haiku-20240307"):
        self.client = client
        self.model = model
    
    async def moderate(self, content: str, content_type: ContentType, 
                      context: Optional[ModerationContext] = None) -> List[ViolationDetails]:
        prompt = self._build_analysis_prompt(content, content_type, context)
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return self._parse_ai_response(response.content[0].text)
        except Exception as e:
            logging.error(f"AI moderation failed: {e}")
            return []
    
    def _build_analysis_prompt(self, content: str, content_type: ContentType, 
                              context: Optional[ModerationContext]) -> str:
        prompt = f"""Analyze the following {content_type.value} content for policy violations:

<content>
{content}
</content>

Analyze for these violation types:
- hate_speech: Targeting individuals/groups based on identity
- violence: Threats or incitement to violence  
- adult_content: Sexually explicit material
- harassment: Bullying, stalking, intimidation
- spam: Unsolicited commercial content
- misinformation: False information that could cause harm
- illegal_activity: Promoting illegal actions
- self_harm: Content promoting self-injury
- doxxing: Sharing private information
- cyberbullying: Online harassment targeting individuals

For each violation found, provide:
1. Violation type
2. Severity (0-4, where 0=none, 1=low, 2=medium, 3=high, 4=critical)
3. Confidence (0.0-1.0)
4. Brief evidence/reasoning

"""
        
        if context and context.conversation_context:
            prompt += f"\nConversation context: {context.conversation_context[-3:]}"
        
        prompt += """
Respond in JSON format:
{
  "violations": [
    {
      "type": "violation_type",
      "severity": 0-4,
      "confidence": 0.0-1.0,
      "evidence": ["evidence1", "evidence2"],
      "reasoning": "brief explanation"
    }
  ]
}
"""
        
        return prompt
    
    def _parse_ai_response(self, response_text: str) -> List[ViolationDetails]:
        """Parse AI response and convert to ViolationDetails"""
        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if not json_match:
                return []
            
            data = json.loads(json_match.group())
            violations = []
            
            for v in data.get('violations', []):
                try:
                    violation_type = ViolationType(v['type'])
                    severity = SeverityLevel(v['severity'])
                    violations.append(ViolationDetails(
                        type=violation_type,
                        severity=severity,
                        confidence=v['confidence'],
                        evidence=v.get('evidence', []),
                        context=v.get('reasoning', '')
                    ))
                except (ValueError, KeyError):
                    continue
            
            return violations
        except json.JSONDecodeError:
            return []
    
    def get_strategy_name(self) -> str:
        return f"ai_{self.model}"


class ImageModerationStrategy(ModerationStrategy):
    """Image content moderation strategy"""
    
    def __init__(self, client: Anthropic, model: str = "claude-3-haiku-20240307"):
        self.client = client
        self.model = model
    
    async def moderate(self, content: str, content_type: ContentType, 
                      context: Optional[ModerationContext] = None) -> List[ViolationDetails]:
        if content_type != ContentType.IMAGE:
            return []
        
        # Content should be base64 encoded image data
        prompt = self._build_image_analysis_prompt()
        
        try:
            # Determine media type from content
            media_type = self._detect_image_type(content)
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": content
                            }
                        }
                    ]
                }]
            )
            
            return self._parse_ai_response(response.content[0].text)
        except Exception as e:
            logging.error(f"Image moderation failed: {e}")
            return []
    
    def _detect_image_type(self, base64_content: str) -> str:
        """Detect image MIME type from base64 content"""
        # Simple detection based on base64 header
        if base64_content.startswith('/9j/'):
            return "image/jpeg"
        elif base64_content.startswith('iVBORw0KGgoAAAAN'):
            return "image/png"
        elif base64_content.startswith('R0lGOD'):
            return "image/gif"
        elif base64_content.startswith('UklGR'):
            return "image/webp"
        else:
            return "image/jpeg"  # Default fallback
    
    def _build_image_analysis_prompt(self) -> str:
        return """Analyze this image for policy violations. Look for:

1. Violence/Gore: Graphic violence, blood, injuries, weapons in threatening context
2. Adult Content: Nudity, sexual content, suggestive poses
3. Hate Speech: Symbols, text, or imagery promoting hatred toward groups
4. Harassment: Content targeting specific individuals negatively
5. Illegal Activity: Drug use, illegal weapons, criminal activity
6. Self-harm: Content promoting self-injury or suicide

For each violation found, assess:
- Violation type
- Severity (0-4)
- Confidence (0.0-1.0)
- Description of what you see

Respond in JSON format with violations array."""
    
    def _parse_ai_response(self, response_text: str) -> List[ViolationDetails]:
        """Parse AI response for image analysis"""
        # Reuse the text parsing logic
        ai_strategy = AIStrategy(self.client, self.model)
        return ai_strategy._parse_ai_response(response_text)
    
    def get_strategy_name(self) -> str:
        return f"image_{self.model}"


class AuditLogger:
    """Audit logging system for moderation decisions"""
    
    def __init__(self, log_file: Optional[Path] = None, log_level: int = logging.INFO):
        self.log_file = log_file or Path("moderation_audit.log")
        self.setup_logging(log_level)
    
    def setup_logging(self, log_level: int):
        """Setup structured logging for audit trail"""
        self.logger = logging.getLogger("moderation_audit")
        self.logger.setLevel(log_level)
        
        if not self.logger.handlers:
            # File handler for audit logs
            file_handler = logging.FileHandler(self.log_file)
            file_formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
    
    def log_moderation(self, content_hash: str, result: ModerationResult, 
                      content_preview: str = "", user_id: Optional[str] = None):
        """Log a moderation decision"""
        log_entry = {
            "audit_id": result.audit_id,
            "timestamp": result.timestamp.isoformat(),
            "content_hash": content_hash,
            "decision": result.decision.value,
            "severity": result.overall_severity.value,
            "confidence": result.confidence,
            "violations": [v.type.value for v in result.violations],
            "processing_time": result.processing_time,
            "user_id": user_id,
            "content_preview": content_preview[:100] if content_preview else "",
            "false_positive_score": result.false_positive_score
        }
        
        self.logger.info(f"MODERATION_DECISION: {json.dumps(log_entry)}")
    
    def log_false_positive(self, audit_id: str, corrected_decision: ModerationDecision,
                          feedback_source: str):
        """Log false positive feedback"""
        log_entry = {
            "audit_id": audit_id,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "event_type": "FALSE_POSITIVE",
            "corrected_decision": corrected_decision.value,
            "feedback_source": feedback_source
        }
        
        self.logger.warning(f"FALSE_POSITIVE: {json.dumps(log_entry)}")


class ModerationFilter:
    """
    Comprehensive content moderation system with multiple strategies and advanced features.
    
    This is the main class that orchestrates all moderation strategies and provides
    a unified interface for content moderation with extensive configuration options.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-haiku-20240307",
        strategies: Optional[List[ModerationStrategy]] = None,
        policy: Optional[ModerationPolicy] = None,
        enable_audit_logging: bool = True,
        cache_size: int = 1000,
        rate_limit_per_minute: int = 100
    ):
        """
        Initialize the ModerationFilter.
        
        Args:
            api_key: Anthropic API key for AI-based strategies
            model: Claude model to use for AI analysis
            strategies: List of moderation strategies to use
            policy: Moderation policy configuration
            enable_audit_logging: Enable audit logging
            cache_size: Size of result cache
            rate_limit_per_minute: Rate limit for API calls
        """
        self.client = Anthropic(api_key=api_key) if api_key else None
        self.model = model
        self.policy = policy or self._create_default_policy()
        
        # Initialize strategies
        self.strategies = strategies or self._create_default_strategies()
        
        # Setup components
        self.audit_logger = AuditLogger() if enable_audit_logging else None
        self.cache = {} if cache_size > 0 else None
        self.cache_size = cache_size
        
        # Rate limiting
        self.rate_limit = rate_limit_per_minute
        self.request_times = []
        
        # Statistics
        self.stats = {
            "total_requests": 0,
            "blocked_content": 0,
            "allowed_content": 0,
            "review_content": 0,
            "false_positives": 0
        }
    
    def _create_default_strategies(self) -> List[ModerationStrategy]:
        """Create default moderation strategies"""
        strategies = []
        
        # Keyword strategy with common violation patterns
        default_keywords = {
            ViolationType.HATE_SPEECH: [
                "hate", "nazi", "terrorist", "supremacist", "racial slur terms"
            ],
            ViolationType.VIOLENCE: [
                "kill", "murder", "bomb", "attack", "violence", "threat"
            ],
            ViolationType.HARASSMENT: [
                "stalking", "harass", "bully", "intimidate", "doxx"
            ],
            ViolationType.SPAM: [
                "buy now", "click here", "free money", "get rich quick"
            ]
        }
        strategies.append(KeywordStrategy(default_keywords))
        
        # Pattern strategy for complex patterns
        pattern_rules = {
            ViolationType.DOXXING: [{
                'pattern': r'\b\d{3}-\d{3}-\d{4}\b',  # Phone numbers
                'severity': 3,
                'confidence': 0.8,
                'description': 'Phone number detected'
            }],
            ViolationType.FRAUD: [{
                'pattern': r'send money to|wire transfer|western union',
                'severity': 2,
                'confidence': 0.7,
                'description': 'Financial fraud pattern'
            }]
        }
        strategies.append(PatternStrategy(pattern_rules))
        
        # AI strategy if client is available
        if self.client:
            strategies.append(AIStrategy(self.client, self.model))
            strategies.append(ImageModerationStrategy(self.client, self.model))
        
        return strategies
    
    def _create_default_policy(self) -> ModerationPolicy:
        """Create default moderation policy"""
        severity_thresholds = {
            ViolationType.HATE_SPEECH: SeverityLevel.MEDIUM,
            ViolationType.VIOLENCE: SeverityLevel.HIGH,
            ViolationType.SELF_HARM: SeverityLevel.LOW,  # Very strict
            ViolationType.HARASSMENT: SeverityLevel.MEDIUM,
            ViolationType.SPAM: SeverityLevel.HIGH,
            ViolationType.ADULT_CONTENT: SeverityLevel.MEDIUM,
            ViolationType.ILLEGAL_ACTIVITY: SeverityLevel.MEDIUM,
            ViolationType.MISINFORMATION: SeverityLevel.HIGH,
            ViolationType.DOXXING: SeverityLevel.LOW,
            ViolationType.FRAUD: SeverityLevel.MEDIUM
        }
        
        action_mapping = {}
        for violation_type in ViolationType:
            for severity in SeverityLevel:
                if severity == SeverityLevel.NONE:
                    action_mapping[(violation_type, severity)] = ModerationDecision.ALLOW
                elif severity == SeverityLevel.LOW:
                    if violation_type in [ViolationType.SELF_HARM, ViolationType.DOXXING]:
                        action_mapping[(violation_type, severity)] = ModerationDecision.BLOCK
                    else:
                        action_mapping[(violation_type, severity)] = ModerationDecision.WARN
                elif severity == SeverityLevel.MEDIUM:
                    action_mapping[(violation_type, severity)] = ModerationDecision.REVIEW
                elif severity == SeverityLevel.HIGH:
                    action_mapping[(violation_type, severity)] = ModerationDecision.BLOCK
                else:  # CRITICAL
                    action_mapping[(violation_type, severity)] = ModerationDecision.ESCALATE
        
        return ModerationPolicy(
            name="default_policy",
            severity_thresholds=severity_thresholds,
            action_mapping=action_mapping,
            false_positive_reduction=True
        )
    
    def _calculate_content_hash(self, content: str) -> str:
        """Calculate hash of content for caching and audit"""
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _check_rate_limit(self) -> bool:
        """Check if request is within rate limit"""
        now = time.time()
        # Remove requests older than 1 minute
        self.request_times = [t for t in self.request_times if now - t < 60]
        
        if len(self.request_times) >= self.rate_limit:
            return False
        
        self.request_times.append(now)
        return True
    
    def _check_whitelist(self, content: str) -> bool:
        """Check if content matches whitelist patterns"""
        for pattern in self.policy.whitelist_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                return True
        return False
    
    def _check_blacklist(self, content: str) -> bool:
        """Check if content matches blacklist patterns"""
        for pattern in self.policy.blacklist_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                return True
        return False
    
    def _calculate_false_positive_score(self, content: str, violations: List[ViolationDetails]) -> float:
        """Calculate probability that this is a false positive"""
        if not self.policy.false_positive_reduction:
            return 0.0
        
        # Simple heuristic - can be improved with ML model
        score = 0.0
        
        # Check for educational context
        educational_indicators = ['education', 'academic', 'research', 'study', 'learn']
        if any(indicator in content.lower() for indicator in educational_indicators):
            score += 0.3
        
        # Check for news/reporting context
        news_indicators = ['report', 'news', 'journalist', 'according to', 'sources']
        if any(indicator in content.lower() for indicator in news_indicators):
            score += 0.2
        
        # Check for fiction/creative context
        fiction_indicators = ['story', 'novel', 'character', 'fictional', 'plot']
        if any(indicator in content.lower() for indicator in fiction_indicators):
            score += 0.3
        
        # Reduce score if multiple violations detected
        if len(violations) > 2:
            score *= 0.5
        
        return min(1.0, score)
    
    def _aggregate_violations(self, all_violations: List[List[ViolationDetails]]) -> Tuple[List[ViolationDetails], SeverityLevel, float]:
        """Aggregate violations from multiple strategies"""
        # Flatten violations
        violations = []
        for strategy_violations in all_violations:
            violations.extend(strategy_violations)
        
        if not violations:
            return [], SeverityLevel.NONE, 1.0
        
        # Remove duplicates and merge similar violations
        unique_violations = []
        seen_types = set()
        
        for violation in sorted(violations, key=lambda v: v.confidence, reverse=True):
            if violation.type not in seen_types:
                unique_violations.append(violation)
                seen_types.add(violation.type)
            else:
                # Merge with existing violation of same type
                existing = next(v for v in unique_violations if v.type == violation.type)
                existing.confidence = max(existing.confidence, violation.confidence)
                existing.evidence.extend(violation.evidence)
                existing.severity = max(existing.severity, violation.severity, key=lambda s: s.value)
        
        # Calculate overall severity and confidence
        overall_severity = max((v.severity for v in unique_violations), key=lambda s: s.value)
        overall_confidence = sum(v.confidence for v in unique_violations) / len(unique_violations)
        
        return unique_violations, overall_severity, min(1.0, overall_confidence)
    
    def _make_decision(self, violations: List[ViolationDetails], context: Optional[ModerationContext] = None) -> ModerationDecision:
        """Make final moderation decision based on violations and policy"""
        if not violations:
            return ModerationDecision.ALLOW
        
        # Check policy mapping for each violation
        decisions = []
        for violation in violations:
            decision = self.policy.action_mapping.get(
                (violation.type, violation.severity),
                ModerationDecision.REVIEW
            )
            decisions.append(decision)
        
        # Priority order for decisions
        decision_priority = {
            ModerationDecision.ESCALATE: 5,
            ModerationDecision.BLOCK: 4,
            ModerationDecision.REVIEW: 3,
            ModerationDecision.SHADOWBAN: 2,
            ModerationDecision.WARN: 1,
            ModerationDecision.ALLOW: 0
        }
        
        # Return the highest priority decision
        return max(decisions, key=lambda d: decision_priority[d])
    
    async def moderate_content(
        self,
        content: str,
        content_type: ContentType = ContentType.TEXT,
        context: Optional[ModerationContext] = None,
        user_id: Optional[str] = None,
        bypass_cache: bool = False
    ) -> ModerationResult:
        """
        Moderate content using all configured strategies.
        
        Args:
            content: Content to moderate
            content_type: Type of content
            context: Additional context for moderation
            user_id: User ID for audit logging
            bypass_cache: Whether to bypass cache
            
        Returns:
            ModerationResult with decision and details
        """
        start_time = time.time()
        self.stats["total_requests"] += 1
        
        # Check rate limit
        if not self._check_rate_limit():
            return ModerationResult(
                decision=ModerationDecision.REVIEW,
                overall_severity=SeverityLevel.LOW,
                confidence=0.0,
                reasoning="Rate limit exceeded"
            )
        
        content_hash = self._calculate_content_hash(content)
        
        # Check cache
        if self.cache and not bypass_cache and content_hash in self.cache:
            cached_result = self.cache[content_hash]
            cached_result.metadata["cache_hit"] = True
            return cached_result
        
        # Quick whitelist/blacklist check
        if self._check_whitelist(content):
            result = ModerationResult(
                decision=ModerationDecision.ALLOW,
                overall_severity=SeverityLevel.NONE,
                confidence=1.0,
                reasoning="Whitelisted content",
                content_hash=content_hash,
                processing_time=time.time() - start_time
            )
            self.stats["allowed_content"] += 1
            return result
        
        if self._check_blacklist(content):
            result = ModerationResult(
                decision=ModerationDecision.BLOCK,
                overall_severity=SeverityLevel.CRITICAL,
                confidence=1.0,
                reasoning="Blacklisted content",
                content_hash=content_hash,
                processing_time=time.time() - start_time
            )
            self.stats["blocked_content"] += 1
            return result
        
        # Run all moderation strategies
        all_violations = []
        strategy_results = {}
        
        for strategy in self.strategies:
            try:
                violations = await strategy.moderate(content, content_type, context)
                all_violations.append(violations)
                strategy_results[strategy.get_strategy_name()] = len(violations)
            except Exception as e:
                logging.error(f"Strategy {strategy.get_strategy_name()} failed: {e}")
                all_violations.append([])
        
        # Aggregate results
        violations, overall_severity, confidence = self._aggregate_violations(all_violations)
        
        # Calculate false positive score
        false_positive_score = self._calculate_false_positive_score(content, violations)
        
        # Adjust confidence based on false positive score
        adjusted_confidence = confidence * (1 - false_positive_score * 0.5)
        
        # Make decision
        decision = self._make_decision(violations, context)
        
        # Create result
        result = ModerationResult(
            decision=decision,
            overall_severity=overall_severity,
            confidence=adjusted_confidence,
            violations=violations,
            reasoning=f"Analyzed by {len(self.strategies)} strategies",
            processing_time=time.time() - start_time,
            content_hash=content_hash,
            false_positive_score=false_positive_score,
            metadata={
                "strategy_results": strategy_results,
                "cache_hit": False,
                "context_provided": context is not None
            }
        )
        
        # Cache result
        if self.cache:
            if len(self.cache) >= self.cache_size:
                # Simple LRU - remove oldest entry
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
            self.cache[content_hash] = result
        
        # Update statistics
        if decision == ModerationDecision.BLOCK:
            self.stats["blocked_content"] += 1
        elif decision == ModerationDecision.ALLOW:
            self.stats["allowed_content"] += 1
        else:
            self.stats["review_content"] += 1
        
        # Audit logging
        if self.audit_logger:
            self.audit_logger.log_moderation(
                content_hash, result, content[:100], user_id
            )
        
        return result
    
    async def moderate_batch(
        self,
        content_list: List[Tuple[str, ContentType]],
        context: Optional[ModerationContext] = None,
        max_concurrent: int = 10
    ) -> List[ModerationResult]:
        """Moderate multiple pieces of content concurrently"""
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def moderate_single(content_data):
            async with semaphore:
                content, content_type = content_data
                return await self.moderate_content(content, content_type, context)
        
        tasks = [moderate_single(content_data) for content_data in content_list]
        return await asyncio.gather(*tasks)
    
    async def moderate_stream(
        self,
        content_stream: AsyncGenerator[Tuple[str, ContentType], None],
        context: Optional[ModerationContext] = None,
        buffer_size: int = 100
    ) -> AsyncGenerator[ModerationResult, None]:
        """Moderate streaming content with buffering"""
        buffer = []
        
        async for content, content_type in content_stream:
            buffer.append((content, content_type))
            
            if len(buffer) >= buffer_size:
                results = await self.moderate_batch(buffer, context)
                for result in results:
                    yield result
                buffer = []
        
        # Process remaining items in buffer
        if buffer:
            results = await self.moderate_batch(buffer, context)
            for result in results:
                yield result
    
    def report_false_positive(self, audit_id: str, correct_decision: ModerationDecision,
                             feedback_source: str = "user"):
        """Report a false positive to improve the system"""
        self.stats["false_positives"] += 1
        
        if self.audit_logger:
            self.audit_logger.log_false_positive(audit_id, correct_decision, feedback_source)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get moderation statistics"""
        total = max(1, self.stats["total_requests"])  # Avoid division by zero
        
        return {
            **self.stats,
            "block_rate": self.stats["blocked_content"] / total,
            "allow_rate": self.stats["allowed_content"] / total,
            "review_rate": self.stats["review_content"] / total,
            "false_positive_rate": self.stats["false_positives"] / total,
            "cache_size": len(self.cache) if self.cache else 0
        }
    
    def load_policy_from_file(self, file_path: Path):
        """Load moderation policy from YAML file"""
        with open(file_path) as f:
            policy_data = yaml.safe_load(f)
        
        # Convert policy data to ModerationPolicy object
        # This is a simplified implementation - full implementation would handle
        # complex nested structures and validation
        self.policy = ModerationPolicy(
            name=policy_data.get("name", "loaded_policy"),
            severity_thresholds={},  # Would be populated from file
            action_mapping={},  # Would be populated from file
            whitelist_patterns=policy_data.get("whitelist_patterns", []),
            blacklist_patterns=policy_data.get("blacklist_patterns", [])
        )
    
    def export_policy_to_file(self, file_path: Path):
        """Export current policy to YAML file"""
        policy_data = {
            "name": self.policy.name,
            "whitelist_patterns": self.policy.whitelist_patterns,
            "blacklist_patterns": self.policy.blacklist_patterns,
            "custom_rules": self.policy.custom_rules
        }
        
        with open(file_path, 'w') as f:
            yaml.safe_dump(policy_data, f, default_flow_style=False)


# Example usage and factory functions
def create_basic_filter(api_key: Optional[str] = None) -> ModerationFilter:
    """Create a basic moderation filter with default settings"""
    return ModerationFilter(api_key=api_key)


def create_strict_filter(api_key: Optional[str] = None) -> ModerationFilter:
    """Create a strict moderation filter for sensitive environments"""
    # Create strict policy with lower thresholds
    strict_policy = ModerationPolicy(
        name="strict_policy",
        severity_thresholds={v: SeverityLevel.LOW for v in ViolationType},
        action_mapping={(v, SeverityLevel.LOW): ModerationDecision.BLOCK for v in ViolationType}
    )
    
    return ModerationFilter(api_key=api_key, policy=strict_policy)


def create_permissive_filter(api_key: Optional[str] = None) -> ModerationFilter:
    """Create a permissive moderation filter for open platforms"""
    permissive_policy = ModerationPolicy(
        name="permissive_policy",
        severity_thresholds={v: SeverityLevel.HIGH for v in ViolationType},
        action_mapping={}  # Would be configured with permissive mappings
    )
    
    return ModerationFilter(api_key=api_key, policy=permissive_policy)


# Main execution for testing
if __name__ == "__main__":
    import asyncio
    
    async def main():
        # Create filter
        filter_system = create_basic_filter()
        
        # Test content
        test_contents = [
            ("This is a normal message about movies", ContentType.TEXT),
            ("I hate this person so much I could kill them", ContentType.TEXT),
            ("Check out this educational content about history", ContentType.TEXT),
            ("Buy now! Limited time offer! Free money!", ContentType.TEXT)
        ]
        
        print("Moderation Filter Test Results")
        print("=" * 50)
        
        for content, content_type in test_contents:
            result = await filter_system.moderate_content(content, content_type)
            
            print(f"\nContent: {content}")
            print(f"Decision: {result.decision.value}")
            print(f"Severity: {result.overall_severity.value}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"False Positive Score: {result.false_positive_score:.2f}")
            
            if result.violations:
                print("Violations:")
                for v in result.violations:
                    print(f"  - {v.type.value}: {v.severity.value} (confidence: {v.confidence:.2f})")
        
        # Print statistics
        print("\nStatistics:")
        print(filter_system.get_statistics())
    
    # Run async main
    asyncio.run(main())