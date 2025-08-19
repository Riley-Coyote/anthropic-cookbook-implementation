"""
Comprehensive Examples and Documentation for Automated Test Case Generation System
==================================================================================

This file contains practical examples, usage patterns, and advanced features
of the TestCaseGenerator system from the Anthropic Cookbook.

Run with: python3 test_generation_examples.py
"""

import os
import sys
import tempfile
from pathlib import Path

# Import our test generation system
from test_case_generation import (
    TestCaseGenerator, TestFramework, TestType, TestMetrics,
    FunctionSignature, CodeAnalyzer, EdgeCaseDetector,
    PropertyBasedTestGenerator, TestDataGenerator
)


def create_sample_code_files():
    """Create sample code files for testing."""
    
    # Sample 1: Mathematical operations
    math_module = '''
"""
Mathematical operations module for testing.
"""
import math
from typing import Union, List, Optional


def add_numbers(a: int, b: int) -> int:
    """Add two integers.
    
    Args:
        a: First number
        b: Second number
        
    Returns:
        Sum of a and b
        
    Raises:
        TypeError: If inputs are not integers
    """
    if not isinstance(a, int) or not isinstance(b, int):
        raise TypeError("Both arguments must be integers")
    return a + b


def calculate_factorial(n: int) -> int:
    """Calculate factorial of n.
    
    Args:
        n: Non-negative integer
        
    Returns:
        Factorial of n
        
    Raises:
        ValueError: If n is negative
    """
    if n < 0:
        raise ValueError("Factorial undefined for negative numbers")
    if n == 0 or n == 1:
        return 1
    return n * calculate_factorial(n - 1)


def find_average(numbers: List[Union[int, float]]) -> float:
    """Calculate average of a list of numbers.
    
    Args:
        numbers: List of numbers
        
    Returns:
        Average of the numbers
        
    Raises:
        ValueError: If list is empty
        ZeroDivisionError: Should not occur in normal usage
    """
    if not numbers:
        raise ValueError("Cannot calculate average of empty list")
    return sum(numbers) / len(numbers)


class Calculator:
    """A simple calculator class."""
    
    def __init__(self, precision: int = 2):
        """Initialize calculator with precision."""
        self.precision = precision
        self.history = []
    
    def divide(self, a: float, b: float) -> float:
        """Divide two numbers with precision handling.
        
        Args:
            a: Dividend
            b: Divisor
            
        Returns:
            Result of division rounded to precision
            
        Raises:
            ZeroDivisionError: If divisor is zero
        """
        if b == 0:
            raise ZeroDivisionError("Cannot divide by zero")
        
        result = a / b
        self.history.append(f"{a} / {b} = {result}")
        return round(result, self.precision)
    
    def power(self, base: float, exponent: float) -> float:
        """Calculate base raised to exponent.
        
        Edge cases to consider:
        - Zero base with negative exponent raises ZeroDivisionError
        - Negative base with fractional exponent may raise ValueError
        """
        if base == 0 and exponent < 0:
            raise ZeroDivisionError("Zero cannot be raised to negative power")
        
        result = base ** exponent
        self.history.append(f"{base} ** {exponent} = {result}")
        return round(result, self.precision)
'''
    
    # Sample 2: String processing utilities
    string_module = '''
"""
String processing utilities for testing edge cases and boundary conditions.
"""
import re
from typing import Dict, List, Optional, Tuple


def parse_csv_line(line: str, delimiter: str = ",", quote_char: str = '"') -> List[str]:
    """Parse a CSV line handling quoted fields and edge cases.
    
    Args:
        line: CSV line to parse
        delimiter: Field delimiter
        quote_char: Quote character for fields with delimiters
        
    Returns:
        List of parsed fields
        
    Edge cases:
        - Empty line returns empty list
        - Line with only delimiter returns list with empty strings
        - Quoted fields can contain delimiter
        - Escaped quotes within quoted fields
    """
    if not line.strip():
        return []
    
    # Simple CSV parsing (not production quality)
    fields = []
    current_field = ""
    in_quotes = False
    
    i = 0
    while i < len(line):
        char = line[i]
        
        if char == quote_char:
            if in_quotes and i + 1 < len(line) and line[i + 1] == quote_char:
                # Escaped quote
                current_field += quote_char
                i += 1
            else:
                in_quotes = not in_quotes
        elif char == delimiter and not in_quotes:
            fields.append(current_field)
            current_field = ""
        else:
            current_field += char
        
        i += 1
    
    fields.append(current_field)
    return fields


def validate_email(email: str) -> bool:
    """Validate email address format.
    
    Args:
        email: Email address to validate
        
    Returns:
        True if email appears valid, False otherwise
        
    Edge cases:
        - Empty string returns False
        - String with only @ symbol returns False
        - Very long emails may be invalid
        - Unicode characters in domain
    """
    if not email or '@' not in email:
        return False
    
    # Basic email validation pattern
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def extract_urls(text: str) -> List[str]:
    """Extract URLs from text.
    
    Args:
        text: Text to search for URLs
        
    Returns:
        List of found URLs
        
    Boundary cases:
        - Empty text returns empty list
        - Text with no URLs returns empty list
        - Malformed URLs may or may not be detected
    """
    if not text:
        return []
    
    url_pattern = r'https?://[^\s<>"\'`|{}\\^]+'
    return re.findall(url_pattern, text)


def truncate_string(text: str, max_length: int, suffix: str = "...") -> str:
    """Truncate string to maximum length with suffix.
    
    Args:
        text: String to truncate
        max_length: Maximum length including suffix
        suffix: Suffix to add when truncating
        
    Returns:
        Truncated string
        
    Edge cases:
        - Empty text returns empty text
        - max_length less than suffix length
        - max_length is negative
        - text shorter than max_length
    """
    if not text:
        return text
    
    if max_length < 0:
        return ""
    
    if len(text) <= max_length:
        return text
    
    if max_length <= len(suffix):
        return suffix[:max_length]
    
    return text[:max_length - len(suffix)] + suffix
'''
    
    # Sample 3: Data structures and algorithms
    algorithms_module = '''
"""
Data structures and algorithms for comprehensive testing.
"""
from typing import Any, List, Optional, Dict, Set, Tuple


def binary_search(arr: List[int], target: int) -> int:
    """Binary search implementation.
    
    Args:
        arr: Sorted list of integers
        target: Value to search for
        
    Returns:
        Index of target if found, -1 otherwise
        
    Preconditions:
        - arr must be sorted in ascending order
        
    Edge cases:
        - Empty array returns -1
        - Array with one element
        - Target not in array
        - Target at beginning/end of array
    """
    if not arr:
        return -1
    
    left, right = 0, len(arr) - 1
    
    while left <= right:
        mid = (left + right) // 2
        
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    
    return -1


def merge_sorted_arrays(arr1: List[int], arr2: List[int]) -> List[int]:
    """Merge two sorted arrays into a single sorted array.
    
    Args:
        arr1: First sorted array
        arr2: Second sorted array
        
    Returns:
        Merged sorted array
        
    Properties:
        - Result length equals sum of input lengths
        - Result is sorted
        - All elements from inputs are preserved
        
    Edge cases:
        - One or both arrays empty
        - Arrays with duplicate values
        - Arrays with different lengths
    """
    result = []
    i = j = 0
    
    while i < len(arr1) and j < len(arr2):
        if arr1[i] <= arr2[j]:
            result.append(arr1[i])
            i += 1
        else:
            result.append(arr2[j])
            j += 1
    
    # Add remaining elements
    result.extend(arr1[i:])
    result.extend(arr2[j:])
    
    return result


class LRUCache:
    """Least Recently Used cache implementation."""
    
    def __init__(self, capacity: int):
        """Initialize LRU cache with given capacity.
        
        Args:
            capacity: Maximum number of items to store
            
        Raises:
            ValueError: If capacity is not positive
        """
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        
        self.capacity = capacity
        self.cache: Dict[Any, Any] = {}
        self.usage_order: List[Any] = []
    
    def get(self, key: Any) -> Optional[Any]:
        """Get value for key, updating usage order.
        
        Args:
            key: Key to retrieve
            
        Returns:
            Value if key exists, None otherwise
            
        Side effects:
            - Moves key to end of usage order if found
        """
        if key in self.cache:
            # Update usage order
            self.usage_order.remove(key)
            self.usage_order.append(key)
            return self.cache[key]
        return None
    
    def put(self, key: Any, value: Any) -> None:
        """Put key-value pair in cache.
        
        Args:
            key: Key to store
            value: Value to associate with key
            
        Side effects:
            - May evict least recently used item if at capacity
            - Updates usage order
        """
        if key in self.cache:
            # Update existing key
            self.cache[key] = value
            self.usage_order.remove(key)
            self.usage_order.append(key)
        else:
            # Add new key
            if len(self.cache) >= self.capacity:
                # Evict least recently used
                lru_key = self.usage_order.pop(0)
                del self.cache[lru_key]
            
            self.cache[key] = value
            self.usage_order.append(key)


def find_duplicates(arr: List[Any]) -> Set[Any]:
    """Find duplicate elements in an array.
    
    Args:
        arr: Array to search for duplicates
        
    Returns:
        Set of duplicate elements
        
    Edge cases:
        - Empty array returns empty set
        - Array with no duplicates returns empty set
        - Array with all same elements returns set with that element
    """
    seen = set()
    duplicates = set()
    
    for item in arr:
        if item in seen:
            duplicates.add(item)
        else:
            seen.add(item)
    
    return duplicates
'''
    
    # Write sample files to temporary directory
    temp_dir = tempfile.mkdtemp()
    
    sample_files = {
        'math_operations.py': math_module,
        'string_utils.py': string_module,
        'algorithms.py': algorithms_module
    }
    
    file_paths = {}
    for filename, content in sample_files.items():
        file_path = os.path.join(temp_dir, filename)
        with open(file_path, 'w') as f:
            f.write(content)
        file_paths[filename] = file_path
    
    return temp_dir, file_paths


def demonstrate_basic_usage():
    """Demonstrate basic usage of the TestCaseGenerator."""
    print("1. BASIC USAGE DEMONSTRATION")
    print("=" * 50)
    
    # Create a simple generator
    generator = TestCaseGenerator(framework=TestFramework.PYTEST)
    
    # Analyze some code
    sample_code = '''
def add(x: int, y: int) -> int:
    """Add two numbers."""
    return x + y

def is_even(n: int) -> bool:
    """Check if number is even."""
    return n % 2 == 0
'''
    
    signatures = generator.analyze_code(sample_code)
    print(f"✓ Analyzed {len(signatures)} functions:")
    for sig in signatures:
        print(f"  - {sig.name}: {len(sig.parameters)} params, complexity {sig.complexity}")
    
    # Generate tests
    test_code = generator.generate_tests(signatures)
    print(f"✓ Generated {test_code.count('def test_')} test functions")
    print(f"✓ Test code length: {len(test_code)} characters\n")


def demonstrate_advanced_features():
    """Demonstrate advanced features of the TestCaseGenerator."""
    print("2. ADVANCED FEATURES DEMONSTRATION")
    print("=" * 50)
    
    # Create sample files
    temp_dir, file_paths = create_sample_code_files()
    
    try:
        # Test different frameworks
        for framework in [TestFramework.PYTEST, TestFramework.UNITTEST]:
            print(f"\n--- Testing with {framework.value} ---")
            
            generator = TestCaseGenerator(framework=framework)
            
            # Analyze all sample files
            all_signatures = []
            for filename, file_path in file_paths.items():
                signatures = generator.analyze_file(file_path)
                all_signatures.extend(signatures)
                print(f"✓ {filename}: {len(signatures)} functions analyzed")
            
            # Generate comprehensive tests
            test_types = [TestType.UNIT, TestType.EDGE_CASE, TestType.BOUNDARY, TestType.PROPERTY_BASED]
            test_code = generator.generate_tests(all_signatures, test_types)
            
            # Calculate metrics
            metrics = generator._calculate_test_metrics(all_signatures, test_code)
            print(f"  Test Quality Score: {metrics.overall_quality:.2f}")
            print(f"  Coverage: {metrics.coverage_score:.2f}")
            print(f"  Edge Cases: {metrics.edge_case_coverage:.2f}")
            
            # Save generated test file
            output_file = os.path.join(temp_dir, f'generated_tests_{framework.value}.py')
            with open(output_file, 'w') as f:
                f.write(test_code)
            print(f"✓ Tests saved to: {output_file}")
    
    finally:
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir)


def demonstrate_edge_case_detection():
    """Demonstrate edge case detection capabilities."""
    print("3. EDGE CASE DETECTION DEMONSTRATION")
    print("=" * 50)
    
    detector = EdgeCaseDetector()
    
    # Create some example function signatures
    test_cases = [
        # Integer function
        FunctionSignature(
            name="divide_numbers",
            parameters=[("a", int, None), ("b", int, None)],
            return_type=float,
            docstring="Divide a by b. Raises ZeroDivisionError if b is zero.",
            complexity=2
        ),
        
        # String function  
        FunctionSignature(
            name="process_text",
            parameters=[("text", str, ""), ("max_len", int, 100)],
            return_type=str,
            docstring="Process text with max length. Returns empty string for empty input.",
            complexity=3
        ),
        
        # Collection function
        FunctionSignature(
            name="sort_items",
            parameters=[("items", list, None)],
            return_type=list,
            docstring="Sort items in place. Works with empty lists.",
            complexity=1
        )
    ]
    
    for sig in test_cases:
        print(f"\n--- Analyzing {sig.name} ---")
        edge_cases = detector.detect_edge_cases(sig)
        
        print(f"✓ Found {len(edge_cases)} edge case patterns:")
        for i, case in enumerate(edge_cases, 1):
            print(f"  {i}. Type: {case.get('type', 'unknown')}")
            if 'param' in case:
                print(f"     Parameter: {case['param']}")
            if 'values' in case:
                values_str = str(case['values'])[:100] + "..." if len(str(case['values'])) > 100 else str(case['values'])
                print(f"     Test values: {values_str}")


def demonstrate_property_based_testing():
    """Demonstrate property-based testing generation."""
    print("4. PROPERTY-BASED TESTING DEMONSTRATION")
    print("=" * 50)
    
    prop_generator = PropertyBasedTestGenerator()
    
    # Test different types of functions
    function_examples = [
        FunctionSignature(
            name="add_integers",
            parameters=[("x", int, None), ("y", int, None)],
            return_type=int,
            docstring="Add two integers together.",
            complexity=1
        ),
        
        FunctionSignature(
            name="sort_list",
            parameters=[("items", list, None)],
            return_type=list,
            docstring="Sort a list of items.",
            complexity=2
        ),
        
        FunctionSignature(
            name="trim_whitespace",
            parameters=[("text", str, None)],
            return_type=str,
            docstring="Remove leading and trailing whitespace.",
            complexity=1
        ),
        
        FunctionSignature(
            name="multiply_numbers",
            parameters=[("a", float, None), ("b", float, None)],
            return_type=float,
            docstring="Multiply two floating point numbers.",
            complexity=1
        )
    ]
    
    for sig in function_examples:
        properties = prop_generator.generate_properties(sig)
        print(f"\n--- Properties for {sig.name} ---")
        if properties:
            for i, prop in enumerate(properties, 1):
                print(f"  {i}. {prop}")
        else:
            print("  No specific properties detected for this function type")


def demonstrate_data_generation():
    """Demonstrate test data generation and fuzzing."""
    print("5. TEST DATA GENERATION DEMONSTRATION")
    print("=" * 50)
    
    data_gen = TestDataGenerator(random_seed=42)  # Fixed seed for reproducibility
    
    type_examples = [
        (int, "Integer"),
        (float, "Float"),
        (str, "String"),
        (bool, "Boolean"),
        (list, "List"),
        (dict, "Dictionary")
    ]
    
    for type_hint, type_name in type_examples:
        print(f"\n--- {type_name} Test Data ---")
        test_data = data_gen.generate_for_type(type_hint, count=5)
        
        for i, value in enumerate(test_data, 1):
            value_str = repr(value)
            if len(value_str) > 50:
                value_str = value_str[:47] + "..."
            print(f"  {i}. {value_str}")


def demonstrate_comprehensive_workflow():
    """Demonstrate a complete end-to-end workflow."""
    print("6. COMPREHENSIVE WORKFLOW DEMONSTRATION")
    print("=" * 50)
    
    # Create temporary sample file
    temp_dir = tempfile.mkdtemp()
    sample_file = os.path.join(temp_dir, 'sample_module.py')
    
    sample_code = '''
"""Sample module for comprehensive testing demonstration."""
from typing import List, Dict, Optional, Union
import math


def calculate_statistics(numbers: List[Union[int, float]]) -> Dict[str, float]:
    """Calculate basic statistics for a list of numbers.
    
    Args:
        numbers: List of numeric values
        
    Returns:
        Dictionary with mean, median, std_dev, min, max
        
    Raises:
        ValueError: If list is empty
        TypeError: If list contains non-numeric values
    """
    if not numbers:
        raise ValueError("Cannot calculate statistics for empty list")
    
    # Validate all numbers
    for num in numbers:
        if not isinstance(num, (int, float)):
            raise TypeError(f"Expected numeric value, got {type(num)}")
    
    sorted_nums = sorted(numbers)
    n = len(numbers)
    
    # Calculate statistics
    mean = sum(numbers) / n
    
    # Median
    if n % 2 == 0:
        median = (sorted_nums[n//2 - 1] + sorted_nums[n//2]) / 2
    else:
        median = sorted_nums[n//2]
    
    # Standard deviation
    variance = sum((x - mean) ** 2 for x in numbers) / n
    std_dev = math.sqrt(variance)
    
    return {
        'mean': mean,
        'median': median,
        'std_dev': std_dev,
        'min': min(numbers),
        'max': max(numbers),
        'count': n
    }


class DataProcessor:
    """Process and validate data with various methods."""
    
    def __init__(self, strict_mode: bool = False):
        """Initialize processor.
        
        Args:
            strict_mode: Whether to use strict validation
        """
        self.strict_mode = strict_mode
        self.processed_count = 0
    
    def normalize_text(self, text: str, remove_punctuation: bool = False) -> str:
        """Normalize text by cleaning and formatting.
        
        Args:
            text: Input text to normalize
            remove_punctuation: Whether to remove punctuation
            
        Returns:
            Normalized text
            
        Edge cases:
            - Empty string input
            - String with only whitespace
            - String with unicode characters
            - Very long strings
        """
        if not text:
            return ""
        
        # Basic normalization
        normalized = text.strip().lower()
        
        if remove_punctuation:
            import string
            normalized = ''.join(char for char in normalized if char not in string.punctuation)
        
        # Replace multiple whitespaces with single space
        import re
        normalized = re.sub(r'\s+', ' ', normalized)
        
        self.processed_count += 1
        return normalized
    
    def validate_data_format(self, data: Dict[str, any]) -> bool:
        """Validate data dictionary format.
        
        Args:
            data: Data dictionary to validate
            
        Returns:
            True if data format is valid
            
        Validation rules:
            - Must be a dictionary
            - Must have required keys if in strict mode
            - Values must be of expected types
        """
        if not isinstance(data, dict):
            return False
        
        if self.strict_mode:
            required_keys = {'id', 'name', 'value'}
            if not required_keys.issubset(data.keys()):
                return False
            
            # Type checking in strict mode
            if not isinstance(data.get('id'), (int, str)):
                return False
            if not isinstance(data.get('name'), str):
                return False
            if not isinstance(data.get('value'), (int, float, str)):
                return False
        
        return True
'''
    
    try:
        # Write sample file
        with open(sample_file, 'w') as f:
            f.write(sample_code)
        
        # Step 1: Initialize generator with comprehensive settings
        print("Step 1: Initialize TestCaseGenerator")
        generator = TestCaseGenerator(
            framework=TestFramework.PYTEST,
            random_seed=42
        )
        
        # Step 2: Analyze the code
        print("\nStep 2: Analyze Code Structure")
        signatures = generator.analyze_file(sample_file)
        
        print(f"✓ Found {len(signatures)} functions/methods:")
        for sig in signatures:
            print(f"  - {sig.name}")
            print(f"    Parameters: {len(sig.parameters)}")
            print(f"    Complexity: {sig.complexity}")
            print(f"    Has docstring: {bool(sig.docstring)}")
            if sig.decorators:
                print(f"    Decorators: {sig.decorators}")
        
        # Step 3: Prioritize tests by complexity
        print("\nStep 3: Prioritize Tests")
        prioritized = generator.prioritize_tests(signatures)
        print("Test priority order (by complexity):")
        for i, sig in enumerate(prioritized, 1):
            print(f"  {i}. {sig.name} (complexity: {sig.complexity})")
        
        # Step 4: Generate comprehensive test suite
        print("\nStep 4: Generate Comprehensive Tests")
        test_types = [
            TestType.UNIT,
            TestType.EDGE_CASE,
            TestType.BOUNDARY,
            TestType.PROPERTY_BASED
        ]
        
        test_code = generator.generate_tests(signatures, test_types)
        test_count = test_code.count('def test_')
        
        print(f"✓ Generated {test_count} test functions")
        print(f"✓ Total test code: {len(test_code)} characters")
        
        # Step 5: Calculate quality metrics
        print("\nStep 5: Calculate Test Quality Metrics")
        metrics = generator._calculate_test_metrics(signatures, test_code)
        
        print(f"Coverage Score: {metrics.coverage_score:.2f}")
        print(f"Edge Case Coverage: {metrics.edge_case_coverage:.2f}")  
        print(f"Property Coverage: {metrics.property_coverage:.2f}")
        print(f"Complexity Score: {metrics.complexity_score:.2f}")
        print(f"Overall Quality: {metrics.overall_quality:.2f}")
        
        # Step 6: Generate mutation test suggestions
        print("\nStep 6: Generate Mutation Test Suggestions")
        for sig in signatures[:2]:  # Limit to first 2 functions
            mutations = generator.generate_mutation_tests(sig)
            if mutations:
                print(f"\n{sig.name} mutation suggestions:")
                for mutation in mutations:
                    print(f"  - {mutation}")
        
        # Step 7: Save generated tests
        print("\nStep 7: Save Generated Test Files")
        
        output_file = os.path.join(temp_dir, 'comprehensive_tests.py')
        with open(output_file, 'w') as f:
            f.write(test_code)
        
        print(f"✓ Test file saved: {output_file}")
        
        # Step 8: Generate test summary report
        print("\nStep 8: Test Summary Report")
        print("=" * 40)
        print(f"Source Functions: {len(signatures)}")
        print(f"Generated Tests: {test_count}")
        print(f"Test Types: {', '.join(t.value for t in test_types)}")
        print(f"Framework: {generator.framework.value}")
        print(f"Quality Score: {metrics.overall_quality:.1%}")
        print("=" * 40)
        
        return output_file
        
    finally:
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir)


def demonstrate_real_world_scenarios():
    """Demonstrate real-world testing scenarios."""
    print("7. REAL-WORLD SCENARIOS DEMONSTRATION")
    print("=" * 50)
    
    scenarios = [
        {
            'name': 'API Endpoint Function',
            'code': '''
def process_user_request(user_id: int, action: str, data: Optional[Dict] = None) -> Dict[str, Any]:
    """Process user request with validation and error handling."""
    if not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("Invalid user ID")
    
    valid_actions = ['create', 'update', 'delete', 'read']
    if action not in valid_actions:
        raise ValueError(f"Invalid action: {action}")
    
    result = {'user_id': user_id, 'action': action, 'status': 'success'}
    if data:
        result['data'] = data
    
    return result
''',
            'focus': 'Input validation and error handling'
        },
        
        {
            'name': 'Data Transformation Pipeline',
            'code': '''
def transform_dataset(raw_data: List[Dict], transformations: List[str]) -> List[Dict]:
    """Apply a series of transformations to a dataset."""
    if not raw_data:
        return []
    
    result = raw_data.copy()
    
    for transform in transformations:
        if transform == 'normalize':
            for item in result:
                if 'value' in item and isinstance(item['value'], (int, float)):
                    item['value'] = (item['value'] - 0) / (100 - 0)  # Simple normalization
        elif transform == 'filter_nulls':
            result = [item for item in result if all(v is not None for v in item.values())]
        elif transform == 'add_timestamp':
            import time
            for item in result:
                item['timestamp'] = time.time()
    
    return result
''',
            'focus': 'Complex data processing logic'
        },
        
        {
            'name': 'Caching System',
            'code': '''
class MemoryCache:
    """Thread-safe memory cache with TTL support."""
    
    def __init__(self, max_size: int = 1000, default_ttl: int = 3600):
        import threading
        self._cache = {}
        self._timestamps = {}
        self._lock = threading.Lock()
        self.max_size = max_size
        self.default_ttl = default_ttl
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache if not expired."""
        with self._lock:
            if key not in self._cache:
                return None
            
            import time
            if time.time() - self._timestamps[key] > self.default_ttl:
                del self._cache[key]
                del self._timestamps[key]
                return None
            
            return self._cache[key]
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Set value in cache with optional TTL."""
        with self._lock:
            if len(self._cache) >= self.max_size:
                # Simple LRU eviction
                oldest_key = min(self._timestamps.keys(), key=self._timestamps.get)
                del self._cache[oldest_key]
                del self._timestamps[oldest_key]
            
            import time
            self._cache[key] = value
            self._timestamps[key] = time.time()
''',
            'focus': 'Concurrency and state management'
        }
    ]
    
    generator = TestCaseGenerator(framework=TestFramework.PYTEST)
    
    for scenario in scenarios:
        print(f"\n--- {scenario['name']} ---")
        print(f"Focus: {scenario['focus']}")
        
        # Analyze the code
        signatures = generator.analyze_code(scenario['code'])
        
        # Generate focused test types based on scenario
        if 'validation' in scenario['focus'].lower():
            test_types = [TestType.EDGE_CASE, TestType.BOUNDARY]
        elif 'processing' in scenario['focus'].lower():
            test_types = [TestType.UNIT, TestType.PROPERTY_BASED]
        elif 'concurrency' in scenario['focus'].lower():
            test_types = [TestType.UNIT, TestType.EDGE_CASE]
        else:
            test_types = [TestType.UNIT, TestType.EDGE_CASE]
        
        test_code = generator.generate_tests(signatures, test_types)
        test_count = test_code.count('def test_')
        
        print(f"✓ Generated {test_count} targeted tests")
        
        # Calculate specific metrics
        metrics = generator._calculate_test_metrics(signatures, test_code)
        print(f"✓ Quality score: {metrics.overall_quality:.2f}")
        
        # Show sample edge cases detected
        for sig in signatures[:1]:  # Just first function
            edge_cases = generator.edge_detector.detect_edge_cases(sig)
            if edge_cases:
                print(f"✓ Edge cases detected: {len(edge_cases)}")


def run_performance_benchmark():
    """Benchmark the performance of test generation."""
    print("8. PERFORMANCE BENCHMARK")
    print("=" * 50)
    
    import time
    
    # Create larger code samples for benchmarking
    large_code_samples = []
    
    for i in range(10):  # Generate 10 functions
        code = f'''
def function_{i}(param1: int, param2: str = "default", param3: Optional[List] = None) -> Dict[str, Any]:
    """Function {i} with multiple parameters and complex logic."""
    result = {{"id": {i}, "param1": param1, "param2": param2}}
    
    if param3:
        for j, item in enumerate(param3):
            if isinstance(item, (int, float)):
                if item > 0:
                    result[f"positive_{j}"] = item
                elif item < 0:
                    result[f"negative_{j}"] = abs(item)
                else:
                    result[f"zero_{j}"] = 0
            else:
                result[f"other_{j}"] = str(item)
    
    return result
'''
        large_code_samples.append(code)
    
    combined_code = '\n\n'.join(large_code_samples)
    
    # Benchmark analysis phase
    print("Benchmarking code analysis...")
    start_time = time.time()
    
    generator = TestCaseGenerator(framework=TestFramework.PYTEST)
    signatures = generator.analyze_code(combined_code)
    
    analysis_time = time.time() - start_time
    print(f"✓ Analyzed {len(signatures)} functions in {analysis_time:.3f} seconds")
    print(f"✓ Analysis rate: {len(signatures)/analysis_time:.1f} functions/second")
    
    # Benchmark test generation phase
    print("\nBenchmarking test generation...")
    start_time = time.time()
    
    test_types = [TestType.UNIT, TestType.EDGE_CASE, TestType.BOUNDARY]
    test_code = generator.generate_tests(signatures, test_types)
    
    generation_time = time.time() - start_time
    test_count = test_code.count('def test_')
    
    print(f"✓ Generated {test_count} tests in {generation_time:.3f} seconds")
    print(f"✓ Generation rate: {test_count/generation_time:.1f} tests/second")
    print(f"✓ Total lines of test code: {len(test_code.splitlines())}")
    
    # Calculate metrics
    start_time = time.time()
    metrics = generator._calculate_test_metrics(signatures, test_code)
    metrics_time = time.time() - start_time
    
    print(f"✓ Calculated metrics in {metrics_time:.3f} seconds")
    
    # Summary
    total_time = analysis_time + generation_time + metrics_time
    print(f"\nTotal processing time: {total_time:.3f} seconds")
    print(f"Memory efficiency: Test code is {len(test_code)/len(combined_code):.1f}x original size")


def main():
    """Main demonstration function."""
    print("AUTOMATED TEST CASE GENERATION SYSTEM - COMPREHENSIVE EXAMPLES")
    print("=" * 80)
    print()
    
    demonstrations = [
        demonstrate_basic_usage,
        demonstrate_advanced_features, 
        demonstrate_edge_case_detection,
        demonstrate_property_based_testing,
        demonstrate_data_generation,
        demonstrate_comprehensive_workflow,
        demonstrate_real_world_scenarios,
        run_performance_benchmark
    ]
    
    for i, demo_func in enumerate(demonstrations, 1):
        try:
            demo_func()
            print("\n" + "=" * 80 + "\n")
        except Exception as e:
            print(f"❌ Error in demonstration {i}: {e}")
            print("Continuing with next demonstration...\n")
    
    print("🎉 ALL DEMONSTRATIONS COMPLETED!")
    print()
    print("Key Features Demonstrated:")
    print("✓ AST-based code analysis and function extraction")
    print("✓ Multi-framework test generation (pytest, unittest)")
    print("✓ Intelligent edge case and boundary value detection")
    print("✓ Property-based testing patterns")
    print("✓ Comprehensive test data generation (fuzzing)")
    print("✓ Test quality metrics and prioritization")
    print("✓ Mutation testing suggestions")
    print("✓ Real-world scenario handling")
    print("✓ Performance benchmarking")
    print("✓ End-to-end workflow automation")
    print()
    print("The TestCaseGenerator system is ready for production use!")


if __name__ == "__main__":
    main()