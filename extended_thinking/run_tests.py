#!/usr/bin/env python3
"""
Simple test runner for Extended Thinking module.
This runs without requiring pytest installation.
"""

import unittest
import sys
from test_extended_thinking import (
    TestExtendedThinking,
    TestThinkingPatterns,
    TestExtendedThinkingWithTools,
    TestReasoningUtils,
    TestIntegration,
    TestErrorHandling
)


def run_tests():
    """Run all tests and display results"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    test_classes = [
        TestExtendedThinking,
        TestThinkingPatterns,
        TestExtendedThinkingWithTools,
        TestReasoningUtils,
        TestIntegration,
        TestErrorHandling
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.wasSuccessful():
        print("\n✅ All tests passed successfully!")
        return 0
    else:
        print("\n❌ Some tests failed. See details above.")
        return 1


if __name__ == "__main__":
    sys.exit(run_tests())