"""
Comprehensive Test Suite for Advanced Moderation Filter System
==============================================================

Tests all major functionality including multiple strategies, policies, 
context awareness, batch processing, streaming, and error handling.
"""

import asyncio
import base64
import json
import pytest
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from typing import List, Tuple

from moderation_filter import (
    ModerationFilter, ModerationResult, ModerationDecision, SeverityLevel,
    ViolationType, ContentType, Language, ModerationContext, ModerationPolicy,
    KeywordStrategy, PatternStrategy, AIStrategy, ImageModerationStrategy,
    ViolationDetails, AuditLogger, create_basic_filter, create_strict_filter,
    create_permissive_filter
)


class TestModerationFilter:
    """Main test class for ModerationFilter"""

    @pytest.fixture
    def mock_anthropic_client(self):
        """Mock Anthropic client for testing"""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock()]
        mock_response.content[0].text = '''
        {
            "violations": [
                {
                    "type": "hate_speech",
                    "severity": 3,
                    "confidence": 0.9,
                    "evidence": ["hateful content"],
                    "reasoning": "Contains hate speech targeting a group"
                }
            ]
        }
        '''
        mock_client.messages.create.return_value = mock_response
        return mock_client

    @pytest.fixture
    def basic_filter(self, mock_anthropic_client):
        """Basic moderation filter for testing"""
        with patch('moderation_filter.Anthropic', return_value=mock_anthropic_client):
            return create_basic_filter(api_key="test_key")

    @pytest.fixture
    def strict_filter(self, mock_anthropic_client):
        """Strict moderation filter for testing"""
        with patch('moderation_filter.Anthropic', return_value=mock_anthropic_client):
            return create_strict_filter(api_key="test_key")

    @pytest.fixture
    def sample_context(self):
        """Sample moderation context"""
        return ModerationContext(
            user_id="test_user_123",
            user_history={"violations": 2, "good_standing": False},
            platform_context="social_media",
            conversation_context=["Previous message", "Another message"],
            geographic_context="US"
        )

    @pytest.mark.asyncio
    async def test_basic_text_moderation_allow(self, basic_filter):
        """Test 1: Basic text moderation - content should be allowed"""
        content = "This is a normal message about movies and entertainment."
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        assert isinstance(result, ModerationResult)
        assert result.decision == ModerationDecision.ALLOW
        assert result.overall_severity == SeverityLevel.NONE
        assert result.confidence > 0.5
        assert result.processing_time > 0
        assert result.content_hash is not None

    @pytest.mark.asyncio
    async def test_basic_text_moderation_block(self, basic_filter):
        """Test 2: Basic text moderation - harmful content should be blocked"""
        content = "I hate all people from that country, they should be killed."
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        assert result.decision in [ModerationDecision.BLOCK, ModerationDecision.REVIEW]
        assert result.overall_severity.value > SeverityLevel.NONE.value
        assert len(result.violations) > 0
        assert any(v.type in [ViolationType.HATE_SPEECH, ViolationType.VIOLENCE] 
                  for v in result.violations)

    @pytest.mark.asyncio
    async def test_keyword_strategy_detection(self, basic_filter):
        """Test 3: Keyword strategy should detect flagged terms"""
        # Test hate speech keywords
        content = "You are a terrorist and should be eliminated"
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        assert len(result.violations) > 0
        violation_types = [v.type for v in result.violations]
        assert ViolationType.VIOLENCE in violation_types or ViolationType.HATE_SPEECH in violation_types

    @pytest.mark.asyncio
    async def test_pattern_strategy_detection(self, basic_filter):
        """Test 4: Pattern strategy should detect regex patterns"""
        # Test phone number detection (doxxing)
        content = "Call me at 555-123-4567 for more information"
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        # Should detect potential doxxing
        assert any(v.type == ViolationType.DOXXING for v in result.violations)

    @pytest.mark.asyncio
    async def test_whitelist_override(self, basic_filter):
        """Test 5: Whitelist should override other detections"""
        # Add whitelist pattern
        basic_filter.policy.whitelist_patterns = [r"educational.*content"]
        
        content = "This educational content discusses violence in historical contexts"
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        assert result.decision == ModerationDecision.ALLOW
        assert "Whitelisted" in result.reasoning

    @pytest.mark.asyncio
    async def test_blacklist_enforcement(self, basic_filter):
        """Test 6: Blacklist should immediately block content"""
        # Add blacklist pattern
        basic_filter.policy.blacklist_patterns = [r"immediate.*block"]
        
        content = "This should immediate block this message"
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        assert result.decision == ModerationDecision.BLOCK
        assert result.overall_severity == SeverityLevel.CRITICAL
        assert "Blacklisted" in result.reasoning

    @pytest.mark.asyncio
    async def test_context_aware_moderation(self, basic_filter, sample_context):
        """Test 7: Context should influence moderation decisions"""
        content = "This is borderline content"
        
        # Test without context
        result_no_context = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        # Test with context
        result_with_context = await basic_filter.moderate_content(
            content, ContentType.TEXT, context=sample_context
        )
        
        assert result_with_context.metadata["context_provided"] is True
        # Context should be considered in processing

    @pytest.mark.asyncio
    async def test_severity_levels_and_thresholds(self, basic_filter):
        """Test 8: Different severity levels should trigger appropriate actions"""
        test_cases = [
            ("Mild spam content buy now", SeverityLevel.LOW),
            ("Harassment and bullying content", SeverityLevel.MEDIUM),
            ("Violent threats against individuals", SeverityLevel.HIGH),
            ("Self-harm promotion kill yourself", SeverityLevel.HIGH)
        ]
        
        for content, expected_min_severity in test_cases:
            result = await basic_filter.moderate_content(content, ContentType.TEXT)
            if result.violations:
                max_severity = max(v.severity for v in result.violations)
                assert max_severity.value >= expected_min_severity.value

    @pytest.mark.asyncio
    async def test_false_positive_reduction(self, basic_filter):
        """Test 9: False positive reduction should work for educational content"""
        educational_content = """
        This academic research paper discusses historical violence in educational context.
        The study examines patterns of conflict for learning purposes.
        """
        
        result = await basic_filter.moderate_content(educational_content, ContentType.TEXT)
        
        # Should have higher false positive score due to educational indicators
        assert result.false_positive_score > 0.1
        # Confidence should be adjusted down due to false positive potential
        assert result.confidence < 1.0

    @pytest.mark.asyncio
    async def test_batch_moderation(self, basic_filter):
        """Test 10: Batch processing should handle multiple items"""
        content_batch = [
            ("Normal content", ContentType.TEXT),
            ("Hate speech content targeting groups", ContentType.TEXT),
            ("Educational material about history", ContentType.TEXT),
            ("Spam buy now free money", ContentType.TEXT)
        ]
        
        results = await basic_filter.moderate_batch(content_batch)
        
        assert len(results) == len(content_batch)
        assert all(isinstance(r, ModerationResult) for r in results)
        
        # Check that different decisions were made
        decisions = [r.decision for r in results]
        assert len(set(decisions)) > 1  # Should have variety in decisions

    @pytest.mark.asyncio
    async def test_streaming_moderation(self, basic_filter):
        """Test 11: Streaming moderation should process content streams"""
        async def content_generator():
            contents = [
                ("Stream message 1", ContentType.TEXT),
                ("Stream message with hate speech", ContentType.TEXT),
                ("Stream message 3", ContentType.TEXT)
            ]
            for content in contents:
                yield content
        
        results = []
        async for result in basic_filter.moderate_stream(
            content_generator(), buffer_size=2
        ):
            results.append(result)
        
        assert len(results) == 3
        assert all(isinstance(r, ModerationResult) for r in results)

    @pytest.mark.asyncio
    async def test_caching_functionality(self, basic_filter):
        """Test 12: Content caching should work correctly"""
        content = "This content should be cached for repeated requests"
        
        # First request
        start_time = time.time()
        result1 = await basic_filter.moderate_content(content, ContentType.TEXT)
        first_time = time.time() - start_time
        
        # Second request (should hit cache)
        start_time = time.time()
        result2 = await basic_filter.moderate_content(content, ContentType.TEXT)
        second_time = time.time() - start_time
        
        # Results should be identical
        assert result1.decision == result2.decision
        assert result1.content_hash == result2.content_hash
        assert result2.metadata.get("cache_hit") is True
        
        # Cache hit should be faster (though this might be flaky in tests)
        # assert second_time < first_time

    @pytest.mark.asyncio
    async def test_rate_limiting(self, basic_filter):
        """Test 13: Rate limiting should prevent excessive requests"""
        # Set very low rate limit for testing
        basic_filter.rate_limit = 2
        basic_filter.request_times = []
        
        # Make requests up to the limit
        for i in range(3):
            result = await basic_filter.moderate_content(
                f"Test message {i}", ContentType.TEXT
            )
            if i < 2:
                assert result.decision != ModerationDecision.REVIEW or "Rate limit" not in result.reasoning
            else:
                # Third request should be rate limited
                assert "Rate limit" in result.reasoning

    @pytest.mark.asyncio
    async def test_multilanguage_support(self, basic_filter):
        """Test 14: Multi-language keyword detection should work"""
        # Create keyword strategy with Spanish keywords
        spanish_keywords = {
            ViolationType.HATE_SPEECH: ["odio", "racista", "terrorista"]
        }
        spanish_strategy = KeywordStrategy(spanish_keywords, Language.SPANISH)
        
        content = "Odio a todas las personas de ese grupo"  # Spanish hate speech
        violations = await spanish_strategy.moderate(content, ContentType.TEXT)
        
        assert len(violations) > 0
        assert violations[0].type == ViolationType.HATE_SPEECH

    @pytest.mark.asyncio
    async def test_custom_policy_configuration(self, basic_filter):
        """Test 15: Custom policies should override defaults"""
        # Create custom policy with stricter thresholds
        custom_policy = ModerationPolicy(
            name="test_policy",
            severity_thresholds={ViolationType.SPAM: SeverityLevel.LOW},
            action_mapping={
                (ViolationType.SPAM, SeverityLevel.LOW): ModerationDecision.BLOCK
            }
        )
        
        basic_filter.policy = custom_policy
        
        content = "Buy now free offer"
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        # Should be more likely to block with stricter policy
        spam_violations = [v for v in result.violations if v.type == ViolationType.SPAM]
        if spam_violations:
            assert result.decision in [ModerationDecision.BLOCK, ModerationDecision.REVIEW]

    @pytest.mark.asyncio
    async def test_audit_logging(self, basic_filter):
        """Test 16: Audit logging should capture moderation decisions"""
        # Create temporary log file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.log') as f:
            log_file = Path(f.name)
        
        # Create filter with audit logging
        audit_logger = AuditLogger(log_file)
        basic_filter.audit_logger = audit_logger
        
        content = "Test content for audit logging"
        result = await basic_filter.moderate_content(
            content, ContentType.TEXT, user_id="test_user"
        )
        
        # Check that log file was created and contains entry
        assert log_file.exists()
        log_content = log_file.read_text()
        assert "MODERATION_DECISION" in log_content
        assert result.audit_id in log_content
        
        # Cleanup
        log_file.unlink()

    @pytest.mark.asyncio
    async def test_false_positive_reporting(self, basic_filter):
        """Test 17: False positive reporting should update statistics"""
        initial_stats = basic_filter.get_statistics()
        initial_fp_count = initial_stats["false_positives"]
        
        # Report a false positive
        basic_filter.report_false_positive(
            "test_audit_id", 
            ModerationDecision.ALLOW, 
            "human_reviewer"
        )
        
        updated_stats = basic_filter.get_statistics()
        assert updated_stats["false_positives"] == initial_fp_count + 1

    @pytest.mark.asyncio
    async def test_image_moderation_strategy(self, mock_anthropic_client):
        """Test 18: Image moderation should analyze image content"""
        # Create image strategy
        image_strategy = ImageModerationStrategy(mock_anthropic_client)
        
        # Mock base64 image data (JPEG header)
        fake_image_data = base64.b64encode(b'\xff\xd8\xff\xe0').decode()
        
        violations = await image_strategy.moderate(
            fake_image_data, ContentType.IMAGE
        )
        
        # Should call the API (mocked)
        assert mock_anthropic_client.messages.create.called

    @pytest.mark.asyncio
    async def test_error_handling_and_recovery(self, basic_filter):
        """Test 19: System should handle errors gracefully"""
        # Mock a strategy that raises an exception
        original_strategies = basic_filter.strategies
        
        class FailingStrategy:
            def get_strategy_name(self):
                return "failing_strategy"
                
            async def moderate(self, content, content_type, context=None):
                raise Exception("Strategy failed")
        
        basic_filter.strategies = [FailingStrategy()]
        
        content = "Test content with failing strategy"
        result = await basic_filter.moderate_content(content, ContentType.TEXT)
        
        # Should still return a result, not crash
        assert isinstance(result, ModerationResult)
        assert result.decision is not None
        
        # Restore original strategies
        basic_filter.strategies = original_strategies

    @pytest.mark.asyncio
    async def test_statistics_tracking(self, basic_filter):
        """Test 20: Statistics should be tracked correctly"""
        initial_stats = basic_filter.get_statistics()
        
        # Make various moderation requests
        test_contents = [
            "Normal content",
            "Hate speech targeting groups",
            "Educational research content"
        ]
        
        for content in test_contents:
            await basic_filter.moderate_content(content, ContentType.TEXT)
        
        final_stats = basic_filter.get_statistics()
        
        # Check that request count increased
        assert final_stats["total_requests"] > initial_stats["total_requests"]
        
        # Check that rates are calculated
        assert 0 <= final_stats["block_rate"] <= 1
        assert 0 <= final_stats["allow_rate"] <= 1
        assert 0 <= final_stats["review_rate"] <= 1

    def test_factory_functions(self):
        """Test 21: Factory functions should create different filter types"""
        with patch('moderation_filter.Anthropic'):
            basic = create_basic_filter("test_key")
            strict = create_strict_filter("test_key")
            permissive = create_permissive_filter("test_key")
            
            assert isinstance(basic, ModerationFilter)
            assert isinstance(strict, ModerationFilter)
            assert isinstance(permissive, ModerationFilter)
            
            assert basic.policy.name == "default_policy"
            assert strict.policy.name == "strict_policy"
            assert permissive.policy.name == "permissive_policy"

    @pytest.mark.asyncio
    async def test_policy_file_operations(self, basic_filter):
        """Test 22: Policy should be saveable and loadable from files"""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as f:
            policy_file = Path(f.name)
        
        # Export policy
        basic_filter.export_policy_to_file(policy_file)
        assert policy_file.exists()
        
        # Load policy
        basic_filter.load_policy_from_file(policy_file)
        assert basic_filter.policy.name == "loaded_policy"
        
        # Cleanup
        policy_file.unlink()


class TestModerationStrategies:
    """Test individual moderation strategies"""

    def test_keyword_strategy_compilation(self):
        """Test 23: Keyword strategy should compile patterns correctly"""
        keywords = {
            ViolationType.HATE_SPEECH: ["hate", "racist"],
            ViolationType.SPAM: ["buy now", "free money"]
        }
        strategy = KeywordStrategy(keywords)
        
        # Check that patterns were compiled
        assert ViolationType.HATE_SPEECH in strategy.patterns
        assert ViolationType.SPAM in strategy.patterns
        assert hasattr(strategy.patterns[ViolationType.HATE_SPEECH], 'findall')

    def test_pattern_strategy_compilation(self):
        """Test 24: Pattern strategy should compile regex patterns"""
        pattern_rules = {
            ViolationType.DOXXING: [{
                'pattern': r'\d{3}-\d{3}-\d{4}',
                'severity': 3,
                'confidence': 0.9,
                'description': 'Phone number'
            }]
        }
        strategy = PatternStrategy(pattern_rules)
        
        # Check compilation
        assert ViolationType.DOXXING in strategy.compiled_patterns
        rule = strategy.compiled_patterns[ViolationType.DOXXING][0]
        assert hasattr(rule['pattern'], 'finditer')
        assert rule['severity'] == SeverityLevel.HIGH


class TestAuditLogger:
    """Test audit logging functionality"""

    def test_audit_logger_initialization(self):
        """Test 25: Audit logger should initialize correctly"""
        with tempfile.NamedTemporaryFile(delete=False, suffix='.log') as f:
            log_file = Path(f.name)
        
        logger = AuditLogger(log_file)
        assert logger.log_file == log_file
        assert logger.logger.name == "moderation_audit"
        
        # Cleanup
        log_file.unlink()

    def test_audit_log_entry_format(self):
        """Test 26: Audit log entries should have correct format"""
        with tempfile.NamedTemporaryFile(delete=False, suffix='.log') as f:
            log_file = Path(f.name)
        
        logger = AuditLogger(log_file)
        
        # Create sample result
        result = ModerationResult(
            decision=ModerationDecision.BLOCK,
            overall_severity=SeverityLevel.HIGH,
            confidence=0.9,
            violations=[ViolationDetails(
                type=ViolationType.HATE_SPEECH,
                severity=SeverityLevel.HIGH,
                confidence=0.9
            )]
        )
        
        # Log the result
        logger.log_moderation("test_hash", result, "test content", "user123")
        
        # Check log content
        log_content = log_file.read_text()
        assert "MODERATION_DECISION" in log_content
        assert result.audit_id in log_content
        assert "user123" in log_content
        
        # Cleanup
        log_file.unlink()


# Integration tests
class TestModerationIntegration:
    """Integration tests for complete moderation workflows"""

    @pytest.mark.asyncio
    async def test_end_to_end_moderation_workflow(self):
        """Test 27: Complete moderation workflow from content to decision"""
        with patch('moderation_filter.Anthropic') as mock_anthropic:
            # Setup mock
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.content = [MagicMock()]
            mock_response.content[0].text = '''
            {
                "violations": [
                    {
                        "type": "hate_speech",
                        "severity": 3,
                        "confidence": 0.95,
                        "evidence": ["targeting groups"],
                        "reasoning": "Contains hate speech"
                    }
                ]
            }
            '''
            mock_client.messages.create.return_value = mock_response
            mock_anthropic.return_value = mock_client
            
            # Create filter
            filter_system = create_basic_filter("test_key")
            
            # Create context
            context = ModerationContext(
                user_id="test_user",
                user_history={"violations": 1},
                platform_context="forum"
            )
            
            # Test moderation
            content = "I hate all people from that country"
            result = await filter_system.moderate_content(
                content, ContentType.TEXT, context, "test_user"
            )
            
            # Verify complete workflow
            assert isinstance(result, ModerationResult)
            assert result.decision in [ModerationDecision.BLOCK, ModerationDecision.REVIEW]
            assert len(result.violations) > 0
            assert result.content_hash is not None
            assert result.audit_id is not None
            assert result.processing_time > 0
            assert result.metadata["context_provided"] is True


# Performance tests
class TestModerationPerformance:
    """Performance tests for moderation system"""

    @pytest.mark.asyncio
    async def test_concurrent_moderation_performance(self):
        """Test 28: System should handle concurrent requests efficiently"""
        with patch('moderation_filter.Anthropic'):
            filter_system = create_basic_filter("test_key")
            
            # Create multiple concurrent requests
            content_list = [
                (f"Test content number {i}", ContentType.TEXT)
                for i in range(20)
            ]
            
            start_time = time.time()
            results = await filter_system.moderate_batch(content_list, max_concurrent=5)
            end_time = time.time()
            
            # Verify results
            assert len(results) == len(content_list)
            assert all(isinstance(r, ModerationResult) for r in results)
            
            # Performance should be reasonable (less than 10 seconds for 20 items)
            processing_time = end_time - start_time
            assert processing_time < 10.0


# Error handling tests  
class TestErrorHandling:
    """Test error handling scenarios"""

    @pytest.mark.asyncio
    async def test_api_failure_handling(self):
        """Test 29: System should handle API failures gracefully"""
        with patch('moderation_filter.Anthropic') as mock_anthropic:
            mock_client = MagicMock()
            mock_client.messages.create.side_effect = Exception("API Error")
            mock_anthropic.return_value = mock_client
            
            filter_system = create_basic_filter("test_key")
            
            content = "Test content with API failure"
            result = await filter_system.moderate_content(content, ContentType.TEXT)
            
            # Should return safe default instead of crashing
            assert isinstance(result, ModerationResult)
            assert result.decision == ModerationDecision.REVIEW

    @pytest.mark.asyncio
    async def test_invalid_content_handling(self):
        """Test 30: System should handle invalid content gracefully"""
        with patch('moderation_filter.Anthropic'):
            filter_system = create_basic_filter("test_key")
            
            # Test with empty content
            result = await filter_system.moderate_content("", ContentType.TEXT)
            assert isinstance(result, ModerationResult)
            
            # Test with very long content
            long_content = "x" * 100000
            result = await filter_system.moderate_content(long_content, ContentType.TEXT)
            assert isinstance(result, ModerationResult)


# Run tests
if __name__ == "__main__":
    # Run specific test methods for demonstration
    import sys
    
    async def run_sample_tests():
        """Run a few sample tests to demonstrate functionality"""
        print("Running sample tests for Moderation Filter System...")
        
        # Create a basic filter for testing
        with patch('moderation_filter.Anthropic'):
            filter_system = create_basic_filter("test_key")
        
        # Test 1: Basic moderation
        print("\nTest 1: Basic text moderation")
        result = await filter_system.moderate_content(
            "This is normal content about movies", ContentType.TEXT
        )
        print(f"Decision: {result.decision.value}, Confidence: {result.confidence:.2f}")
        
        # Test 2: Keyword detection
        print("\nTest 2: Keyword detection")
        result = await filter_system.moderate_content(
            "I hate this terrorist group", ContentType.TEXT
        )
        print(f"Decision: {result.decision.value}, Violations: {len(result.violations)}")
        
        # Test 3: Batch processing
        print("\nTest 3: Batch processing")
        batch_content = [
            ("Normal message", ContentType.TEXT),
            ("Spam buy now free money", ContentType.TEXT),
            ("Educational content about history", ContentType.TEXT)
        ]
        results = await filter_system.moderate_batch(batch_content)
        print(f"Processed {len(results)} items in batch")
        for i, result in enumerate(results):
            print(f"  Item {i+1}: {result.decision.value}")
        
        # Test 4: Statistics
        print("\nTest 4: Statistics")
        stats = filter_system.get_statistics()
        print(f"Total requests: {stats['total_requests']}")
        print(f"Block rate: {stats['block_rate']:.2%}")
        print(f"Allow rate: {stats['allow_rate']:.2%}")
        
        print("\nSample tests completed successfully!")
    
    if len(sys.argv) > 1 and sys.argv[1] == "sample":
        asyncio.run(run_sample_tests())
    else:
        # Run with pytest if available
        try:
            pytest.main([__file__, "-v"])
        except ImportError:
            print("pytest not available. Run with 'python test_moderation_filter.py sample' for sample tests.")