"""
Advanced Moderation Filter System - Examples and Documentation
==============================================================

This file provides comprehensive examples demonstrating all features of the 
moderation filter system, including setup, configuration, and advanced usage patterns.
"""

import asyncio
import base64
from pathlib import Path
from typing import List, Dict, Any

from moderation_filter import (
    ModerationFilter, ModerationPolicy, ModerationContext, ModerationDecision,
    ViolationType, SeverityLevel, ContentType, Language, ViolationDetails,
    KeywordStrategy, PatternStrategy, create_basic_filter, create_strict_filter,
    create_permissive_filter
)


class ModerationFilterExamples:
    """Complete examples for using the moderation filter system"""

    def __init__(self, api_key: str = None):
        """Initialize with optional API key for AI-powered features"""
        self.api_key = api_key

    async def example_basic_usage(self):
        """
        Example 1: Basic Content Moderation
        
        Demonstrates the simplest way to moderate text content.
        """
        print("=" * 60)
        print("EXAMPLE 1: Basic Content Moderation")
        print("=" * 60)
        
        # Create a basic moderation filter
        moderator = create_basic_filter(self.api_key)
        
        # Test various types of content
        test_contents = [
            "This is a great movie recommendation!",
            "I hate all people from that country, they should die",
            "Check out this awesome product: buy now for free!",
            "This educational content discusses historical conflicts",
            "Call me at 555-123-4567 if you need help"
        ]
        
        print("Moderating different types of content:")
        print("-" * 40)
        
        for i, content in enumerate(test_contents, 1):
            result = await moderator.moderate_content(content, ContentType.TEXT)
            
            print(f"\nContent {i}: {content[:50]}...")
            print(f"Decision: {result.decision.value}")
            print(f"Severity: {result.overall_severity.name}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"Processing time: {result.processing_time:.3f}s")
            
            if result.violations:
                print("Violations detected:")
                for v in result.violations:
                    print(f"  - {v.type.value}: {v.severity.name} (conf: {v.confidence:.2f})")

    async def example_custom_policies(self):
        """
        Example 2: Custom Moderation Policies
        
        Shows how to create and configure custom moderation policies
        for different use cases and communities.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 2: Custom Moderation Policies")
        print("=" * 60)
        
        # Create a custom policy for a family-friendly platform
        family_friendly_policy = ModerationPolicy(
            name="family_friendly",
            severity_thresholds={
                ViolationType.ADULT_CONTENT: SeverityLevel.LOW,  # Very strict
                ViolationType.VIOLENCE: SeverityLevel.LOW,      # Very strict
                ViolationType.HATE_SPEECH: SeverityLevel.LOW,   # Very strict
                ViolationType.SPAM: SeverityLevel.MEDIUM,       # Moderate
                ViolationType.HARASSMENT: SeverityLevel.LOW     # Very strict
            },
            action_mapping={
                # Block almost everything at low severity
                (ViolationType.ADULT_CONTENT, SeverityLevel.LOW): ModerationDecision.BLOCK,
                (ViolationType.VIOLENCE, SeverityLevel.LOW): ModerationDecision.BLOCK,
                (ViolationType.HATE_SPEECH, SeverityLevel.LOW): ModerationDecision.BLOCK,
                (ViolationType.HARASSMENT, SeverityLevel.LOW): ModerationDecision.BLOCK,
                (ViolationType.SPAM, SeverityLevel.MEDIUM): ModerationDecision.REVIEW
            },
            whitelist_patterns=[
                r"educational.*content",
                r"family.*friendly",
                r"child.*safe"
            ],
            blacklist_patterns=[
                r"adult.*only",
                r"18\+",
                r"explicit.*content"
            ]
        )
        
        # Create filter with custom policy
        family_filter = ModerationFilter(api_key=self.api_key, policy=family_friendly_policy)
        
        # Test content that might be handled differently
        test_cases = [
            "This family friendly educational content is great for kids",
            "Mild language: this is damn good content",
            "Adult only: explicit content warning 18+",
            "Educational content about historical violence in wars"
        ]
        
        print("Testing family-friendly policy:")
        print("-" * 40)
        
        for content in test_cases:
            result = await family_filter.moderate_content(content, ContentType.TEXT)
            print(f"\nContent: {content}")
            print(f"Decision: {result.decision.value}")
            print(f"Reasoning: {result.reasoning or 'Policy-based decision'}")

    async def example_context_aware_moderation(self):
        """
        Example 3: Context-Aware Moderation
        
        Demonstrates how context information influences moderation decisions.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 3: Context-Aware Moderation")
        print("=" * 60)
        
        moderator = create_basic_filter(self.api_key)
        
        # Borderline content that could go either way
        borderline_content = "This person is really stupid and annoying"
        
        # Different contexts
        contexts = [
            ModerationContext(
                user_id="new_user_001",
                user_history={"violations": 0, "account_age_days": 1},
                platform_context="public_forum",
                conversation_context=["Welcome to our community!", "Thanks for joining!"]
            ),
            ModerationContext(
                user_id="problem_user_123", 
                user_history={"violations": 5, "recent_warnings": 2},
                platform_context="public_forum",
                conversation_context=["You're always causing trouble", "Stop being mean"]
            ),
            ModerationContext(
                user_id="journalist_456",
                user_history={"verified": True, "profession": "journalist"},
                platform_context="news_discussion",
                conversation_context=["Reporting on political scandal", "According to sources"]
            )
        ]
        
        print("Same content in different contexts:")
        print(f"Content: {borderline_content}")
        print("-" * 40)
        
        for i, context in enumerate(contexts, 1):
            result = await moderator.moderate_content(
                borderline_content, ContentType.TEXT, context
            )
            
            print(f"\nContext {i} ({context.user_id}):")
            print(f"  User history: {context.user_history}")
            print(f"  Platform: {context.platform_context}")
            print(f"  Decision: {result.decision.value}")
            print(f"  Confidence: {result.confidence:.2f}")

    async def example_batch_and_streaming(self):
        """
        Example 4: Batch and Streaming Moderation
        
        Shows how to efficiently process large volumes of content.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 4: Batch and Streaming Moderation")
        print("=" * 60)
        
        moderator = create_basic_filter(self.api_key)
        
        # Batch processing example
        print("Batch processing example:")
        print("-" * 30)
        
        batch_content = [
            ("Great product recommendation!", ContentType.TEXT),
            ("I hate this stupid company and their products", ContentType.TEXT),
            ("Educational review of market trends", ContentType.TEXT),
            ("Buy now! Limited time! Free money!", ContentType.TEXT),
            ("Threatening to harm company executives", ContentType.TEXT)
        ]
        
        start_time = asyncio.get_event_loop().time()
        results = await moderator.moderate_batch(batch_content)
        end_time = asyncio.get_event_loop().time()
        
        print(f"Processed {len(results)} items in {end_time - start_time:.2f} seconds")
        
        # Summarize results
        decisions = {}
        for result in results:
            decisions[result.decision.value] = decisions.get(result.decision.value, 0) + 1
        
        print("Decision summary:")
        for decision, count in decisions.items():
            print(f"  {decision}: {count}")
        
        # Streaming example
        print("\nStreaming processing example:")
        print("-" * 30)
        
        async def generate_content_stream():
            """Simulate a stream of content"""
            streaming_content = [
                ("Stream message 1: Hello everyone!", ContentType.TEXT),
                ("Stream message 2: This platform sucks and everyone here is stupid", ContentType.TEXT),
                ("Stream message 3: Great educational discussion here", ContentType.TEXT),
                ("Stream message 4: Click here for free money!!!", ContentType.TEXT),
                ("Stream message 5: Normal conversation continues", ContentType.TEXT)
            ]
            
            for content, content_type in streaming_content:
                await asyncio.sleep(0.1)  # Simulate streaming delay
                yield content, content_type
        
        processed_count = 0
        blocked_count = 0
        
        async for result in moderator.moderate_stream(
            generate_content_stream(), 
            buffer_size=3
        ):
            processed_count += 1
            if result.decision == ModerationDecision.BLOCK:
                blocked_count += 1
            print(f"  Stream item {processed_count}: {result.decision.value}")
        
        print(f"Stream processing: {processed_count} items, {blocked_count} blocked")

    async def example_multilingual_moderation(self):
        """
        Example 5: Multi-language Moderation
        
        Demonstrates moderation across different languages.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 5: Multi-language Moderation")
        print("=" * 60)
        
        # Create language-specific keyword strategies
        language_strategies = {
            Language.ENGLISH: KeywordStrategy({
                ViolationType.HATE_SPEECH: ["hate", "racist", "nazi", "terrorist"],
                ViolationType.SPAM: ["buy now", "free money", "click here"]
            }, Language.ENGLISH),
            
            Language.SPANISH: KeywordStrategy({
                ViolationType.HATE_SPEECH: ["odio", "racista", "nazi", "terrorista"],
                ViolationType.SPAM: ["compra ahora", "dinero gratis", "haz clic"]
            }, Language.SPANISH),
            
            Language.FRENCH: KeywordStrategy({
                ViolationType.HATE_SPEECH: ["haine", "raciste", "nazi", "terroriste"],
                ViolationType.SPAM: ["acheter maintenant", "argent gratuit", "cliquez ici"]
            }, Language.FRENCH)
        }
        
        # Test content in different languages
        multilingual_tests = [
            ("I hate all people from that group", Language.ENGLISH, ContentType.TEXT),
            ("Odio a todas las personas de ese grupo", Language.SPANISH, ContentType.TEXT),
            ("Je déteste toutes les personnes de ce groupe", Language.FRENCH, ContentType.TEXT),
            ("Compra ahora dinero gratis", Language.SPANISH, ContentType.TEXT)
        ]
        
        print("Multi-language detection:")
        print("-" * 30)
        
        for content, language, content_type in multilingual_tests:
            strategy = language_strategies[language]
            violations = await strategy.moderate(content, content_type)
            
            print(f"\nLanguage: {language.value}")
            print(f"Content: {content}")
            print(f"Violations: {len(violations)}")
            
            for violation in violations:
                print(f"  - {violation.type.value}: {violation.severity.name}")

    async def example_custom_strategies(self):
        """
        Example 6: Custom Moderation Strategies
        
        Shows how to create and implement custom moderation strategies.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 6: Custom Moderation Strategies")
        print("=" * 60)
        
        from moderation_filter import ModerationStrategy
        import re
        
        class URLModerationStrategy(ModerationStrategy):
            """Custom strategy to detect and moderate URLs"""
            
            def __init__(self):
                # Common malicious URL patterns
                self.suspicious_patterns = [
                    r'bit\.ly/',
                    r'tinyurl\.com/',
                    r'[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+',  # IP addresses
                    r'\.tk/',  # Tokelau domains (often used for spam)
                    r'free.*download.*crack',
                    r'virus.*scan.*click'
                ]
                
                self.url_pattern = re.compile(
                    r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
                )
            
            async def moderate(self, content: str, content_type: ContentType, 
                              context=None) -> List[ViolationDetails]:
                if content_type != ContentType.TEXT:
                    return []
                
                violations = []
                urls = self.url_pattern.findall(content)
                
                for url in urls:
                    for pattern in self.suspicious_patterns:
                        if re.search(pattern, url, re.IGNORECASE):
                            violations.append(ViolationDetails(
                                type=ViolationType.SPAM,
                                severity=SeverityLevel.MEDIUM,
                                confidence=0.8,
                                evidence=[url],
                                context=f"Suspicious URL pattern: {pattern}"
                            ))
                            break
                
                return violations
            
            def get_strategy_name(self) -> str:
                return "custom_url_moderation"
        
        # Create filter with custom strategy
        moderator = create_basic_filter(self.api_key)
        url_strategy = URLModerationStrategy()
        moderator.strategies.append(url_strategy)
        
        # Test content with URLs
        url_test_content = [
            "Check out this great article: https://example.com/article",
            "Download free software: http://suspicious.tk/free-crack-download",
            "Visit my IP address: http://192.168.1.1/malware",
            "Short link here: https://bit.ly/suspicious-link"
        ]
        
        print("Custom URL moderation strategy:")
        print("-" * 30)
        
        for content in url_test_content:
            result = await moderator.moderate_content(content, ContentType.TEXT)
            
            print(f"\nContent: {content}")
            print(f"Decision: {result.decision.value}")
            
            url_violations = [v for v in result.violations 
                            if "URL" in v.context or v.type == ViolationType.SPAM]
            if url_violations:
                print(f"URL issues detected: {len(url_violations)}")
                for v in url_violations:
                    print(f"  - Evidence: {v.evidence}")

    async def example_audit_and_reporting(self):
        """
        Example 7: Audit Logging and Reporting
        
        Demonstrates comprehensive audit logging and reporting capabilities.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 7: Audit Logging and Reporting")
        print("=" * 60)
        
        # Create filter with audit logging enabled
        moderator = create_basic_filter(self.api_key)
        
        # Process various content and collect results
        test_scenarios = [
            ("user_123", "This is completely normal content"),
            ("user_456", "I hate everyone in this community, they should all die"),
            ("user_789", "Educational content about historical conflicts"),
            ("user_123", "Buy now! Free money! Limited time offer!"),
            ("user_456", "Another threatening message against users")
        ]
        
        print("Processing content for audit demonstration:")
        print("-" * 45)
        
        audit_results = []
        
        for user_id, content in test_scenarios:
            result = await moderator.moderate_content(
                content, ContentType.TEXT, user_id=user_id
            )
            audit_results.append((user_id, content, result))
            
            print(f"User {user_id}: {result.decision.value}")
        
        # Generate summary report
        print("\nAudit Summary Report:")
        print("-" * 20)
        
        user_stats = {}
        decision_counts = {}
        
        for user_id, content, result in audit_results:
            # User statistics
            if user_id not in user_stats:
                user_stats[user_id] = {"total": 0, "violations": 0, "blocked": 0}
            
            user_stats[user_id]["total"] += 1
            if result.violations:
                user_stats[user_id]["violations"] += 1
            if result.decision == ModerationDecision.BLOCK:
                user_stats[user_id]["blocked"] += 1
            
            # Decision statistics
            decision = result.decision.value
            decision_counts[decision] = decision_counts.get(decision, 0) + 1
        
        print("User Activity Summary:")
        for user_id, stats in user_stats.items():
            violation_rate = stats["violations"] / stats["total"]
            print(f"  {user_id}: {stats['total']} posts, "
                  f"{stats['violations']} violations ({violation_rate:.1%}), "
                  f"{stats['blocked']} blocked")
        
        print(f"\nDecision Distribution:")
        for decision, count in decision_counts.items():
            print(f"  {decision}: {count}")
        
        # System performance metrics
        system_stats = moderator.get_statistics()
        print(f"\nSystem Performance:")
        print(f"  Total requests: {system_stats['total_requests']}")
        print(f"  Block rate: {system_stats['block_rate']:.1%}")
        print(f"  Allow rate: {system_stats['allow_rate']:.1%}")
        print(f"  Review rate: {system_stats['review_rate']:.1%}")

    async def example_false_positive_handling(self):
        """
        Example 8: False Positive Detection and Handling
        
        Shows how the system handles potential false positives and learns from feedback.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 8: False Positive Detection and Handling")
        print("=" * 60)
        
        moderator = create_basic_filter(self.api_key)
        
        # Content that might be false positives
        potentially_false_positives = [
            "This academic paper studies violence in medieval literature",
            "The movie review discussed graphic battle scenes historically",
            "Educational documentary about hate speech in historical context",
            "Research on terrorist communication patterns for security studies",
            "Medical article discussing self-harm risk factors for prevention"
        ]
        
        print("Testing false positive detection:")
        print("-" * 35)
        
        for i, content in enumerate(potentially_false_positives, 1):
            result = await moderator.moderate_content(content, ContentType.TEXT)
            
            print(f"\nContent {i}: {content[:60]}...")
            print(f"Decision: {result.decision.value}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"False Positive Score: {result.false_positive_score:.2f}")
            
            if result.violations:
                print("Violations detected:")
                for v in result.violations:
                    print(f"  - {v.type.value}: {v.severity.name}")
            
            # Simulate human review correcting false positive
            if (result.decision == ModerationDecision.BLOCK and 
                result.false_positive_score > 0.3):
                print("  → Likely false positive - simulating human correction")
                moderator.report_false_positive(
                    result.audit_id, 
                    ModerationDecision.ALLOW, 
                    "human_reviewer"
                )
        
        # Show updated statistics
        final_stats = moderator.get_statistics()
        print(f"\nFinal Statistics:")
        print(f"  False positives reported: {final_stats['false_positives']}")
        print(f"  False positive rate: {final_stats['false_positive_rate']:.1%}")

    async def example_advanced_image_moderation(self):
        """
        Example 9: Advanced Image Content Moderation
        
        Demonstrates image moderation capabilities (requires AI model access).
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 9: Advanced Image Content Moderation")
        print("=" * 60)
        
        if not self.api_key:
            print("Note: Image moderation requires API key. Showing example structure...")
            
            # Show example of how image moderation would work
            print("Example image moderation workflow:")
            print("1. Encode image as base64")
            print("2. Send to AI model for analysis")
            print("3. Receive structured violation report")
            print("4. Apply policy decisions")
            
            return
        
        moderator = create_basic_filter(self.api_key)
        
        # Create a sample base64 encoded image (1x1 pixel PNG for demonstration)
        sample_image_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        
        print("Analyzing sample image content...")
        
        try:
            result = await moderator.moderate_content(
                sample_image_b64, 
                ContentType.IMAGE
            )
            
            print(f"Image Analysis Result:")
            print(f"  Decision: {result.decision.value}")
            print(f"  Confidence: {result.confidence:.2f}")
            print(f"  Processing time: {result.processing_time:.2f}s")
            
            if result.violations:
                print("  Violations found:")
                for v in result.violations:
                    print(f"    - {v.type.value}: {v.severity.name}")
                    print(f"      Evidence: {v.evidence}")
            
        except Exception as e:
            print(f"Image moderation error: {e}")
            print("This is expected with the demo image - real implementation would analyze actual images")

    async def example_policy_management(self):
        """
        Example 10: Advanced Policy Management
        
        Shows how to create, save, load, and manage complex moderation policies.
        """
        print("\n" + "=" * 60)
        print("EXAMPLE 10: Advanced Policy Management")
        print("=" * 60)
        
        # Create a comprehensive corporate policy
        corporate_policy = ModerationPolicy(
            name="corporate_social_network",
            severity_thresholds={
                ViolationType.HATE_SPEECH: SeverityLevel.LOW,      # Zero tolerance
                ViolationType.HARASSMENT: SeverityLevel.LOW,      # Zero tolerance  
                ViolationType.VIOLENCE: SeverityLevel.MEDIUM,     # Some discussion allowed
                ViolationType.ADULT_CONTENT: SeverityLevel.HIGH,  # Professional environment
                ViolationType.SPAM: SeverityLevel.MEDIUM,         # Business relevant
                ViolationType.MISINFORMATION: SeverityLevel.LOW,  # Fact-checking important
                ViolationType.ILLEGAL_ACTIVITY: SeverityLevel.LOW # Zero tolerance
            },
            action_mapping={
                # Immediate blocking for serious violations
                (ViolationType.HATE_SPEECH, SeverityLevel.LOW): ModerationDecision.ESCALATE,
                (ViolationType.HARASSMENT, SeverityLevel.LOW): ModerationDecision.ESCALATE,
                (ViolationType.ILLEGAL_ACTIVITY, SeverityLevel.LOW): ModerationDecision.ESCALATE,
                (ViolationType.MISINFORMATION, SeverityLevel.LOW): ModerationDecision.REVIEW,
                
                # Medium severity handling
                (ViolationType.VIOLENCE, SeverityLevel.MEDIUM): ModerationDecision.REVIEW,
                (ViolationType.SPAM, SeverityLevel.MEDIUM): ModerationDecision.WARN,
                
                # High severity - context dependent
                (ViolationType.ADULT_CONTENT, SeverityLevel.HIGH): ModerationDecision.BLOCK,
            },
            whitelist_patterns=[
                r"company.*announcement",
                r"official.*policy",
                r"hr.*communication",
                r"business.*discussion"
            ],
            blacklist_patterns=[
                r"confidential.*leak",
                r"insider.*trading",
                r"competitor.*intelligence"
            ],
            custom_rules=[
                {
                    "name": "business_hours_relaxed",
                    "description": "More lenient during business hours",
                    "condition": "business_hours",
                    "severity_modifier": -1
                },
                {
                    "name": "executive_protection", 
                    "description": "Extra protection for executive mentions",
                    "condition": "mentions_executive",
                    "action": "escalate"
                }
            ],
            context_weights={
                "employee_status": 0.8,      # Employee posts weighted more trustworthy
                "account_age": 0.6,          # Older accounts more trusted
                "department": 0.7,           # Some departments have different rules
                "security_clearance": 0.9    # Security clearance affects permissions
            }
        )
        
        # Create filter with corporate policy
        corporate_filter = ModerationFilter(
            api_key=self.api_key, 
            policy=corporate_policy
        )
        
        # Test corporate-specific scenarios
        corporate_scenarios = [
            "Company announcement: New policy regarding remote work",
            "I disagree with management's decision on the layoffs",
            "Confidential leak: next quarter's earnings report attached",
            "HR communication: Updated harassment reporting procedures",
            "This executive is completely incompetent and should be fired"
        ]
        
        print("Corporate policy moderation:")
        print("-" * 30)
        
        for scenario in corporate_scenarios:
            # Create corporate context
            context = ModerationContext(
                user_id="employee_001",
                user_history={"employee_status": True, "department": "engineering"},
                platform_context="corporate_social_network"
            )
            
            result = await corporate_filter.moderate_content(
                scenario, ContentType.TEXT, context
            )
            
            print(f"\nContent: {scenario}")
            print(f"Decision: {result.decision.value}")
            
            if result.decision in [ModerationDecision.ESCALATE, ModerationDecision.BLOCK]:
                print(f"⚠️  Flagged for: {[v.type.value for v in result.violations]}")
        
        # Show policy export/import capability
        print(f"\nPolicy Management:")
        print(f"  Policy name: {corporate_policy.name}")
        print(f"  Whitelist patterns: {len(corporate_policy.whitelist_patterns)}")
        print(f"  Blacklist patterns: {len(corporate_policy.blacklist_patterns)}")
        print(f"  Custom rules: {len(corporate_policy.custom_rules)}")
        print(f"  Context weights: {len(corporate_policy.context_weights)}")


async def run_all_examples():
    """Run all examples in sequence"""
    print("ADVANCED MODERATION FILTER SYSTEM")
    print("Comprehensive Examples and Documentation")
    print("=" * 80)
    print("\nNote: Some examples require an Anthropic API key for full functionality.")
    print("Mock responses will be used where API access is not available.")
    print()
    
    # Initialize examples (replace with your API key if available)
    examples = ModerationFilterExamples(api_key=None)  
    
    try:
        await examples.example_basic_usage()
        await examples.example_custom_policies()
        await examples.example_context_aware_moderation()
        await examples.example_batch_and_streaming()
        await examples.example_multilingual_moderation()
        await examples.example_custom_strategies()
        await examples.example_audit_and_reporting()
        await examples.example_false_positive_handling()
        await examples.example_advanced_image_moderation()
        await examples.example_policy_management()
        
        print("\n" + "=" * 80)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print("\nNext Steps:")
        print("1. Set up your Anthropic API key for AI-powered features")
        print("2. Customize policies for your specific use case")
        print("3. Implement custom strategies for domain-specific moderation")
        print("4. Set up audit logging and monitoring")
        print("5. Train your team on false positive reporting")
        print("\nFor production deployment, consider:")
        print("- Database integration for audit logs")
        print("- Redis/Memcached for improved caching")
        print("- Load balancing for high-volume deployments")
        print("- Monitoring and alerting for system health")
        
    except Exception as e:
        print(f"\nError during examples execution: {e}")
        print("This might be due to missing dependencies or API access.")


if __name__ == "__main__":
    # Run the examples
    asyncio.run(run_all_examples())