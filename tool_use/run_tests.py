#!/usr/bin/env python3
"""
Test Runner for Tool Use Implementations
"""

import sys
import subprocess
import argparse
from pathlib import Path


def run_tests(test_files=None, verbose=False, coverage=False):
    """
    Run tests for the tool use implementations
    
    Args:
        test_files: List of specific test files to run (None for all)
        verbose: Whether to run tests in verbose mode
        coverage: Whether to run with coverage reporting
    """
    
    # Base pytest command
    cmd = ["python", "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=.", "--cov-report=html", "--cov-report=term"])
    
    # Add specific test files or run all
    if test_files:
        cmd.extend(test_files)
    else:
        # Run all test files
        test_pattern = "test_*.py"
        cmd.append(test_pattern)
    
    # Add additional pytest options
    cmd.extend([
        "--tb=short",  # Shorter traceback format
        "-x",  # Stop on first failure
        "--disable-warnings"  # Disable warnings for cleaner output
    ])
    
    print(f"Running command: {' '.join(cmd)}")
    print("=" * 60)
    
    try:
        result = subprocess.run(cmd, cwd=Path(__file__).parent)
        return result.returncode == 0
    except Exception as e:
        print(f"Error running tests: {e}")
        return False


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Run tests for tool use implementations")
    parser.add_argument(
        "--files", 
        nargs="+", 
        help="Specific test files to run"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true", 
        help="Run tests in verbose mode"
    )
    parser.add_argument(
        "--coverage", 
        action="store_true", 
        help="Run with coverage reporting"
    )
    parser.add_argument(
        "--module",
        choices=["customer_service", "memory", "parallel", "pydantic", "tool_choice", "all"],
        help="Run tests for specific module"
    )
    
    args = parser.parse_args()
    
    # Map module names to test files
    module_test_map = {
        "customer_service": ["test_customer_service_agent.py"],
        "memory": ["test_memory_system.py"], 
        "parallel": ["test_parallel_tools.py"],
        "pydantic": ["test_pydantic_tools.py"],
        "tool_choice": ["test_tool_choice.py"],
        "all": None  # Run all tests
    }
    
    # Determine which test files to run
    test_files = args.files
    if args.module:
        test_files = module_test_map.get(args.module)
    
    print("Tool Use Implementations - Test Runner")
    print("=" * 40)
    
    if test_files:
        print(f"Running tests for: {', '.join(test_files)}")
    else:
        print("Running all tests")
    
    print()
    
    # Run the tests
    success = run_tests(test_files, args.verbose, args.coverage)
    
    if success:
        print("\n" + "=" * 60)
        print("✅ All tests passed!")
    else:
        print("\n" + "=" * 60)
        print("❌ Some tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()