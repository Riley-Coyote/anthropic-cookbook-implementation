#!/usr/bin/env python3
"""
Simple Demo for Advanced Moderation Filter System
=================================================

This is a standalone demo that showcases the core functionality
without requiring external dependencies like anthropic or yaml.
"""

import asyncio
import json
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


# Simplified core classes for demo
class ContentType(Enum):
    TEXT = "text"
    IMAGE = "image"


class SeverityLevel(Enum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class ModerationDecision(Enum):
    ALLOW = "allow"
    BLOCK = "block"
    REVIEW = "review"
    WARN = "warn"


class ViolationType(Enum):
    HATE_SPEECH = "hate_speech"
    VIOLENCE = "violence"
    SPAM = "spam"
    HARASSMENT = "harassment"


@dataclass
class DemoViolation:
    type: ViolationType
    severity: SeverityLevel
    confidence: float
    evidence: List[str]


@dataclass 
class DemoResult:
    decision: ModerationDecision
    overall_severity: SeverityLevel
    confidence: float
    violations: List[DemoViolation]
    processing_time: float = 0.0


class DemoModerationFilter:
    """Simplified moderation filter for demonstration"""
    
    def __init__(self):
        # Simple keyword lists for demo
        self.hate_keywords = ["hate", "racist", "nazi", "terrorist"]
        self.violence_keywords = ["kill", "murder", "attack", "bomb"]
        self.spam_keywords = ["buy now", "free money", "click here"]
        self.harassment_keywords = ["bully", "harass", "stalk"]
        
        self.stats = {"total": 0, "blocked": 0, "allowed": 0}
    
    async def moderate_content(self, content: str, content_type: ContentType) -> DemoResult:
        """Simple content moderation for demo"""
        start_time = time.time()
        self.stats["total"] += 1
        
        violations = []
        content_lower = content.lower()
        
        # Check for hate speech
        hate_matches = [word for word in self.hate_keywords if word in content_lower]
        if hate_matches:
            violations.append(DemoViolation(
                type=ViolationType.HATE_SPEECH,
                severity=SeverityLevel.HIGH,
                confidence=0.9,
                evidence=hate_matches[:3]
            ))
        
        # Check for violence
        violence_matches = [word for word in self.violence_keywords if word in content_lower]
        if violence_matches:
            violations.append(DemoViolation(
                type=ViolationType.VIOLENCE,
                severity=SeverityLevel.HIGH,
                confidence=0.85,
                evidence=violence_matches[:3]
            ))
        
        # Check for spam
        spam_matches = [word for word in self.spam_keywords if word in content_lower]
        if spam_matches:
            violations.append(DemoViolation(
                type=ViolationType.SPAM,
                severity=SeverityLevel.MEDIUM,
                confidence=0.7,
                evidence=spam_matches[:3]
            ))
        
        # Check for harassment
        harassment_matches = [word for word in self.harassment_keywords if word in content_lower]
        if harassment_matches:
            violations.append(DemoViolation(
                type=ViolationType.HARASSMENT,
                severity=SeverityLevel.MEDIUM,
                confidence=0.75,
                evidence=harassment_matches[:3]
            ))
        
        # Make decision
        if not violations:
            decision = ModerationDecision.ALLOW
            severity = SeverityLevel.NONE
            confidence = 0.95
            self.stats["allowed"] += 1
        else:
            max_severity = max(violations, key=lambda v: v.severity.value).severity
            if max_severity.value >= SeverityLevel.HIGH.value:
                decision = ModerationDecision.BLOCK
                self.stats["blocked"] += 1
            else:
                decision = ModerationDecision.REVIEW
            
            severity = max_severity
            confidence = sum(v.confidence for v in violations) / len(violations)
        
        processing_time = time.time() - start_time
        
        return DemoResult(
            decision=decision,
            overall_severity=severity,
            confidence=confidence,
            violations=violations,
            processing_time=processing_time
        )
    
    def get_statistics(self):
        total = max(1, self.stats["total"])
        return {
            **self.stats,
            "block_rate": self.stats["blocked"] / total,
            "allow_rate": self.stats["allowed"] / total
        }


async def run_demo():
    """Run comprehensive demo of moderation system"""
    print("🛡️  ADVANCED MODERATION FILTER SYSTEM - DEMO")
    print("=" * 60)
    print("This demo showcases core functionality without external dependencies\n")
    
    # Create demo filter
    moderator = DemoModerationFilter()
    
    # Test cases
    test_cases = [
        ("Normal movie recommendation", "This movie is really great, you should watch it!"),
        ("Hate speech", "I hate all people from that country, they are terrorists"),
        ("Violence threats", "I will kill you if you don't stop bothering me"),
        ("Spam content", "Buy now! Free money! Click here for amazing deals!"),
        ("Harassment", "You're so stupid, I'm going to keep harassing you online"),
        ("Educational content", "This historical documentary discusses violence in wars"),
        ("Mixed violations", "I hate this spam! Buy now or I'll kill your account!"),
        ("Clean content", "Thanks for sharing this helpful information with everyone")
    ]
    
    print("🔍 MODERATION RESULTS:")
    print("-" * 40)
    
    results = []
    for category, content in test_cases:
        result = await moderator.moderate_content(content, ContentType.TEXT)
        results.append((category, content, result))
        
        # Display result
        print(f"\n📝 {category}:")
        print(f"   Content: {content[:50]}...")
        print(f"   Decision: {result.decision.value.upper()}")
        print(f"   Severity: {result.overall_severity.name}")
        print(f"   Confidence: {result.confidence:.2f}")
        print(f"   Processing: {result.processing_time*1000:.1f}ms")
        
        if result.violations:
            print(f"   Violations:")
            for v in result.violations:
                print(f"     • {v.type.value}: {v.evidence}")
    
    # Statistics
    print(f"\n📊 SYSTEM STATISTICS:")
    print("-" * 25)
    stats = moderator.get_statistics()
    print(f"   Total Requests: {stats['total']}")
    print(f"   Content Blocked: {stats['blocked']}")
    print(f"   Content Allowed: {stats['allowed']}")
    print(f"   Block Rate: {stats['block_rate']:.1%}")
    print(f"   Allow Rate: {stats['allow_rate']:.1%}")
    
    # Feature showcase
    print(f"\n🚀 DEMONSTRATED FEATURES:")
    print("-" * 30)
    features = [
        "✅ Multi-category violation detection",
        "✅ Confidence scoring and severity levels", 
        "✅ Evidence collection and reporting",
        "✅ Performance tracking and statistics",
        "✅ Flexible decision making logic",
        "✅ Async processing support",
        "✅ Real-time content analysis"
    ]
    
    for feature in features:
        print(f"   {feature}")
    
    print(f"\n🔧 PRODUCTION FEATURES (Full Implementation):")
    print("-" * 50)
    production_features = [
        "🤖 AI-powered analysis with Claude integration",
        "🌍 Multi-language support (12+ languages)",
        "📊 Advanced audit logging and reporting",
        "🎯 Context-aware moderation decisions",
        "⚡ Real-time streaming and batch processing",
        "🛠️ Custom policies and rule engines",
        "🖼️ Image and multimedia content analysis",
        "🔍 False positive reduction algorithms",
        "📈 Comprehensive monitoring and alerting",
        "🔒 Enterprise security and compliance"
    ]
    
    for feature in production_features:
        print(f"   {feature}")
    
    # Summary
    print(f"\n🎯 DEMO SUMMARY:")
    print("-" * 20)
    blocked_content = [cat for cat, _, res in results if res.decision == ModerationDecision.BLOCK]
    allowed_content = [cat for cat, _, res in results if res.decision == ModerationDecision.ALLOW]
    
    print(f"   Blocked: {', '.join(blocked_content)}")
    print(f"   Allowed: {', '.join(allowed_content)}")
    print(f"   Total Processing Time: {sum(r.processing_time for _, _, r in results)*1000:.1f}ms")
    
    print(f"\n✨ Demo completed successfully!")
    print(f"   For full implementation with AI features, see moderation_filter.py")
    print(f"   For comprehensive examples, see moderation_filter_examples.py")
    print(f"   For production deployment guide, see README_moderation_filter.md")


if __name__ == "__main__":
    # Run the demo
    print("Starting Advanced Moderation Filter Demo...\n")
    asyncio.run(run_demo())