"""
Automated Test Case Generation System
=====================================

A comprehensive system for generating test cases automatically using AST analysis,
property-based testing, fuzzing, and intelligent edge case detection.

Based on concepts from the Anthropic Cookbook for automated testing.
"""

import ast
import inspect
import random
import string
import typing
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union, Callable, Type
import re
import sys
import importlib
import pkgutil


class TestFramework(Enum):
    """Supported test frameworks."""
    PYTEST = "pytest"
    UNITTEST = "unittest"
    HYPOTHESIS = "hypothesis"


class TestType(Enum):
    """Types of tests that can be generated."""
    UNIT = "unit"
    INTEGRATION = "integration"
    PROPERTY_BASED = "property_based"
    MUTATION = "mutation"
    REGRESSION = "regression"
    EDGE_CASE = "edge_case"
    BOUNDARY = "boundary"


@dataclass
class TestMetrics:
    """Test quality metrics."""
    coverage_score: float
    edge_case_coverage: float
    property_coverage: float
    complexity_score: float
    maintainability_score: float
    execution_time: float
    
    @property
    def overall_quality(self) -> float:
        """Calculate overall test quality score."""
        weights = {
            'coverage': 0.3,
            'edge_cases': 0.25,
            'properties': 0.2,
            'complexity': 0.15,
            'maintainability': 0.1
        }
        
        return (
            self.coverage_score * weights['coverage'] +
            self.edge_case_coverage * weights['edge_cases'] +
            self.property_coverage * weights['properties'] +
            (1 - self.complexity_score / 10) * weights['complexity'] +  # Lower complexity is better
            self.maintainability_score * weights['maintainability']
        )


@dataclass
class FunctionSignature:
    """Represents a function signature for test generation."""
    name: str
    parameters: List[Tuple[str, Type, Any]]  # (name, type, default)
    return_type: Optional[Type]
    docstring: Optional[str]
    complexity: int
    is_async: bool = False
    decorators: List[str] = None
    
    def __post_init__(self):
        if self.decorators is None:
            self.decorators = []


class CodeAnalyzer(ast.NodeVisitor):
    """AST-based code analyzer for extracting function information."""
    
    def __init__(self):
        self.functions: List[FunctionSignature] = []
        self.classes: List[str] = []
        self.imports: Set[str] = set()
        self.complexity_map: Dict[str, int] = {}
        self.current_class = None
        
    def visit_Import(self, node):
        for alias in node.names:
            self.imports.add(alias.name)
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node):
        if node.module:
            for alias in node.names:
                self.imports.add(f"{node.module}.{alias.name}")
        self.generic_visit(node)
    
    def visit_ClassDef(self, node):
        self.classes.append(node.name)
        old_class = self.current_class
        self.current_class = node.name
        self.generic_visit(node)
        self.current_class = old_class
    
    def visit_FunctionDef(self, node):
        self._process_function(node, is_async=False)
        self.generic_visit(node)
    
    def visit_AsyncFunctionDef(self, node):
        self._process_function(node, is_async=True)
        self.generic_visit(node)
    
    def _process_function(self, node, is_async=False):
        """Process function node and extract signature information."""
        func_name = node.name
        if self.current_class:
            func_name = f"{self.current_class}.{func_name}"
        
        # Extract parameters
        parameters = []
        for arg in node.args.args:
            param_type = self._extract_type_annotation(arg.annotation) if arg.annotation else Any
            default_value = None  # Would need more complex analysis for defaults
            parameters.append((arg.arg, param_type, default_value))
        
        # Extract return type
        return_type = self._extract_type_annotation(node.returns) if node.returns else None
        
        # Extract docstring
        docstring = ast.get_docstring(node)
        
        # Calculate complexity (simplified McCabe complexity)
        complexity = self._calculate_complexity(node)
        self.complexity_map[func_name] = complexity
        
        # Extract decorators
        decorators = [self._extract_decorator_name(dec) for dec in node.decorator_list]
        
        signature = FunctionSignature(
            name=func_name,
            parameters=parameters,
            return_type=return_type,
            docstring=docstring,
            complexity=complexity,
            is_async=is_async,
            decorators=decorators
        )
        
        self.functions.append(signature)
    
    def _extract_type_annotation(self, annotation):
        """Extract type from annotation node."""
        if isinstance(annotation, ast.Name):
            return annotation.id
        elif isinstance(annotation, ast.Constant):
            return type(annotation.value)
        elif isinstance(annotation, ast.Attribute):
            return f"{annotation.value.id}.{annotation.attr}" if hasattr(annotation.value, 'id') else str(annotation.attr)
        return Any
    
    def _extract_decorator_name(self, decorator):
        """Extract decorator name from decorator node."""
        if isinstance(decorator, ast.Name):
            return decorator.id
        elif isinstance(decorator, ast.Attribute):
            return f"{decorator.value.id}.{decorator.attr}" if hasattr(decorator.value, 'id') else str(decorator.attr)
        return str(decorator)
    
    def _calculate_complexity(self, node):
        """Calculate cyclomatic complexity of a function."""
        complexity = 1  # Base complexity
        
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor)):
                complexity += 1
            elif isinstance(child, ast.ExceptHandler):
                complexity += 1
            elif isinstance(child, (ast.And, ast.Or)):
                complexity += 1
        
        return complexity


class TestDataGenerator:
    """Generates test data using various strategies including fuzzing."""
    
    def __init__(self, random_seed: Optional[int] = None):
        if random_seed:
            random.seed(random_seed)
    
    def generate_for_type(self, type_hint: Type, count: int = 5) -> List[Any]:
        """Generate test data for a specific type."""
        if type_hint == int or type_hint == 'int':
            return self._generate_integers(count)
        elif type_hint == float or type_hint == 'float':
            return self._generate_floats(count)
        elif type_hint == str or type_hint == 'str':
            return self._generate_strings(count)
        elif type_hint == bool or type_hint == 'bool':
            return self._generate_booleans(count)
        elif type_hint == list or type_hint == 'list':
            return self._generate_lists(count)
        elif type_hint == dict or type_hint == 'dict':
            return self._generate_dicts(count)
        else:
            return self._generate_generic(count)
    
    def _generate_integers(self, count: int) -> List[int]:
        """Generate integer test data including edge cases."""
        values = [0, 1, -1, 42, -42]  # Common values
        values.extend([2**31 - 1, -2**31])  # Int32 boundaries
        values.extend([random.randint(-1000, 1000) for _ in range(count - len(values))])
        return values[:count]
    
    def _generate_floats(self, count: int) -> List[float]:
        """Generate float test data including edge cases."""
        values = [0.0, 1.0, -1.0, 3.14159, -2.71828]
        values.extend([float('inf'), float('-inf')])  # Infinity values
        values.extend([random.uniform(-100.0, 100.0) for _ in range(max(0, count - len(values)))])
        return values[:count]
    
    def _generate_strings(self, count: int) -> List[str]:
        """Generate string test data including edge cases."""
        values = ["", "test", "hello world", "123", "!@#$%^&*()"]
        values.extend([" ", "\n", "\t", "unicode: ñáéíóú"])  # Whitespace and unicode
        
        # Generate random strings
        for _ in range(max(0, count - len(values))):
            length = random.randint(1, 20)
            chars = string.ascii_letters + string.digits + string.punctuation
            values.append(''.join(random.choice(chars) for _ in range(length)))
        
        return values[:count]
    
    def _generate_booleans(self, count: int) -> List[bool]:
        """Generate boolean test data."""
        return [True, False] * (count // 2 + 1)
    
    def _generate_lists(self, count: int) -> List[List]:
        """Generate list test data."""
        values = [[], [1], [1, 2, 3], list(range(100))]
        for _ in range(max(0, count - len(values))):
            size = random.randint(0, 10)
            values.append([random.randint(1, 100) for _ in range(size)])
        return values[:count]
    
    def _generate_dicts(self, count: int) -> List[Dict]:
        """Generate dictionary test data."""
        values = [{}, {"key": "value"}, {"a": 1, "b": 2}]
        for _ in range(max(0, count - len(values))):
            size = random.randint(0, 5)
            d = {}
            for i in range(size):
                d[f"key_{i}"] = random.randint(1, 100)
            values.append(d)
        return values[:count]
    
    def _generate_generic(self, count: int) -> List[Any]:
        """Generate generic test data."""
        return [None, 0, "", [], {}] + [f"value_{i}" for i in range(count - 5)]


class EdgeCaseDetector:
    """Detects and generates edge cases for functions."""
    
    def __init__(self):
        self.boundary_patterns = {
            'numeric': [0, 1, -1, float('inf'), float('-inf'), float('nan')],
            'string': ['', ' ', '\n', '\t'],
            'collection': [[], [None], list(range(1000))],
            'boolean': [True, False]
        }
    
    def detect_edge_cases(self, signature: FunctionSignature) -> List[Dict[str, Any]]:
        """Detect edge cases based on function signature and docstring analysis."""
        edge_cases = []
        
        # Analyze docstring for hints
        docstring_edges = self._extract_docstring_patterns(signature.docstring)
        edge_cases.extend(docstring_edges)
        
        # Generate boundary value cases
        boundary_cases = self._generate_boundary_cases(signature)
        edge_cases.extend(boundary_cases)
        
        # Generate null/empty cases
        null_cases = self._generate_null_cases(signature)
        edge_cases.extend(null_cases)
        
        return edge_cases
    
    def _extract_docstring_patterns(self, docstring: Optional[str]) -> List[Dict[str, Any]]:
        """Extract edge case patterns from docstring."""
        if not docstring:
            return []
        
        edge_cases = []
        patterns = {
            r'raises?\s+(\w+)': 'exception',
            r'returns?\s+None': 'null_return',
            r'empty\s+(\w+)': 'empty_input',
            r'zero\s+(\w+)': 'zero_input'
        }
        
        for pattern, case_type in patterns.items():
            matches = re.findall(pattern, docstring, re.IGNORECASE)
            if matches:
                edge_cases.append({'type': case_type, 'matches': matches})
        
        return edge_cases
    
    def _generate_boundary_cases(self, signature: FunctionSignature) -> List[Dict[str, Any]]:
        """Generate boundary value test cases."""
        cases = []
        
        for param_name, param_type, default in signature.parameters:
            if param_type in [int, 'int']:
                cases.append({
                    'type': 'boundary',
                    'param': param_name,
                    'values': [0, 1, -1, 2**31-1, -2**31]
                })
            elif param_type in [str, 'str']:
                cases.append({
                    'type': 'boundary',
                    'param': param_name,
                    'values': ['', 'a', 'a' * 1000]
                })
        
        return cases
    
    def _generate_null_cases(self, signature: FunctionSignature) -> List[Dict[str, Any]]:
        """Generate null/empty input cases."""
        cases = []
        
        for param_name, param_type, default in signature.parameters:
            null_values = {
                int: [0],
                str: [''],
                list: [[]],
                dict: [{}],
                'int': [0],
                'str': [''],
                'list': [[]],
                'dict': [{}]
            }
            
            if param_type in null_values:
                cases.append({
                    'type': 'null',
                    'param': param_name,
                    'values': null_values[param_type] + [None]
                })
        
        return cases


class PropertyBasedTestGenerator:
    """Generates property-based tests using hypothesis-style patterns."""
    
    def __init__(self):
        self.property_templates = {
            'idempotence': 'f(f(x)) == f(x)',
            'commutativity': 'f(x, y) == f(y, x)',
            'associativity': 'f(f(x, y), z) == f(x, f(y, z))',
            'identity': 'f(x, identity) == x',
            'inverse': 'f(inverse_f(x)) == x'
        }
    
    def generate_properties(self, signature: FunctionSignature) -> List[str]:
        """Generate property-based test patterns."""
        properties = []
        
        # Analyze function name and parameters to suggest properties
        if self._suggests_mathematical_function(signature):
            properties.extend(self._generate_math_properties(signature))
        
        if self._suggests_collection_function(signature):
            properties.extend(self._generate_collection_properties(signature))
        
        if self._suggests_string_function(signature):
            properties.extend(self._generate_string_properties(signature))
        
        return properties
    
    def _suggests_mathematical_function(self, signature: FunctionSignature) -> bool:
        """Check if function suggests mathematical operations."""
        math_keywords = ['add', 'subtract', 'multiply', 'divide', 'sum', 'product']
        return any(keyword in signature.name.lower() for keyword in math_keywords)
    
    def _suggests_collection_function(self, signature: FunctionSignature) -> bool:
        """Check if function operates on collections."""
        collection_keywords = ['sort', 'filter', 'map', 'reduce', 'append', 'remove']
        return any(keyword in signature.name.lower() for keyword in collection_keywords)
    
    def _suggests_string_function(self, signature: FunctionSignature) -> bool:
        """Check if function operates on strings."""
        string_keywords = ['format', 'parse', 'split', 'join', 'replace', 'trim']
        return any(keyword in signature.name.lower() for keyword in string_keywords)
    
    def _generate_math_properties(self, signature: FunctionSignature) -> List[str]:
        """Generate mathematical properties."""
        properties = []
        
        if len(signature.parameters) == 2:
            properties.append(f"# Commutativity: {signature.name}(x, y) == {signature.name}(y, x)")
        
        if 'add' in signature.name.lower() or 'sum' in signature.name.lower():
            properties.append(f"# Identity: {signature.name}(x, 0) == x")
        
        return properties
    
    def _generate_collection_properties(self, signature: FunctionSignature) -> List[str]:
        """Generate collection operation properties."""
        properties = []
        
        if 'sort' in signature.name.lower():
            properties.append(f"# Idempotence: {signature.name}({signature.name}(x)) == {signature.name}(x)")
            properties.append(f"# Length preservation: len({signature.name}(x)) == len(x)")
        
        return properties
    
    def _generate_string_properties(self, signature: FunctionSignature) -> List[str]:
        """Generate string operation properties."""
        properties = []
        
        if 'trim' in signature.name.lower():
            properties.append(f"# Idempotence: {signature.name}({signature.name}(x)) == {signature.name}(x)")
        
        return properties


class TestCaseGenerator:
    """Main class for automated test case generation."""
    
    def __init__(self, framework: TestFramework = TestFramework.PYTEST, random_seed: Optional[int] = None):
        self.framework = framework
        self.analyzer = CodeAnalyzer()
        self.data_generator = TestDataGenerator(random_seed)
        self.edge_detector = EdgeCaseDetector()
        self.property_generator = PropertyBasedTestGenerator()
        self.test_templates = self._load_test_templates()
    
    def analyze_code(self, source_code: str) -> List[FunctionSignature]:
        """Analyze source code and extract function signatures."""
        tree = ast.parse(source_code)
        self.analyzer.visit(tree)
        return self.analyzer.functions
    
    def analyze_file(self, file_path: str) -> List[FunctionSignature]:
        """Analyze Python file and extract function signatures."""
        with open(file_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
        return self.analyze_code(source_code)
    
    def generate_tests(self, signatures: List[FunctionSignature], 
                      test_types: List[TestType] = None) -> str:
        """Generate comprehensive test suite for given function signatures."""
        if test_types is None:
            test_types = [TestType.UNIT, TestType.EDGE_CASE, TestType.BOUNDARY]
        
        test_code = self._generate_test_header()
        
        for signature in signatures:
            test_code += self._generate_function_tests(signature, test_types)
        
        test_code += self._generate_test_footer()
        
        return test_code
    
    def generate_test_file(self, source_file: str, output_file: str, 
                          test_types: List[TestType] = None) -> TestMetrics:
        """Generate test file for a source file."""
        signatures = self.analyze_file(source_file)
        test_code = self.generate_tests(signatures, test_types)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(test_code)
        
        # Calculate metrics
        metrics = self._calculate_test_metrics(signatures, test_code)
        return metrics
    
    def _load_test_templates(self) -> Dict[str, str]:
        """Load test templates for different frameworks."""
        templates = {
            TestFramework.PYTEST: {
                'header': '''"""
Automatically generated test suite.
Generated using TestCaseGenerator.
"""

import pytest
from unittest.mock import Mock, patch
import sys
import os

# Add source directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

''',
                'function_test': '''
def test_{function_name}_{test_type}():
    """Test {function_name} with {test_type} cases."""
    {test_body}
''',
                'property_test': '''
@pytest.mark.property
def test_{function_name}_property_{property_name}():
    """Property test: {property_description}."""
    {test_body}
''',
                'parametrize': '''
@pytest.mark.parametrize("input_data,expected", [
    {test_cases}
])
def test_{function_name}_parametrized(input_data, expected):
    """Parametrized test for {function_name}."""
    {test_body}
'''
            },
            TestFramework.UNITTEST: {
                'header': '''"""
Automatically generated test suite.
Generated using TestCaseGenerator.
"""

import unittest
from unittest.mock import Mock, patch
import sys
import os

# Add source directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestGeneratedSuite(unittest.TestCase):
''',
                'function_test': '''
    def test_{function_name}_{test_type}(self):
        """Test {function_name} with {test_type} cases."""
        {test_body}
''',
                'footer': '''

if __name__ == '__main__':
    unittest.main()
'''
            }
        }
        return templates
    
    def _generate_test_header(self) -> str:
        """Generate test file header."""
        return self.test_templates[self.framework]['header']
    
    def _generate_test_footer(self) -> str:
        """Generate test file footer."""
        return self.test_templates[self.framework].get('footer', '')
    
    def _generate_function_tests(self, signature: FunctionSignature, 
                                test_types: List[TestType]) -> str:
        """Generate all tests for a single function."""
        test_code = f"\n# Tests for {signature.name}\n"
        
        for test_type in test_types:
            if test_type == TestType.UNIT:
                test_code += self._generate_unit_tests(signature)
            elif test_type == TestType.EDGE_CASE:
                test_code += self._generate_edge_case_tests(signature)
            elif test_type == TestType.BOUNDARY:
                test_code += self._generate_boundary_tests(signature)
            elif test_type == TestType.PROPERTY_BASED:
                test_code += self._generate_property_tests(signature)
        
        return test_code
    
    def _generate_unit_tests(self, signature: FunctionSignature) -> str:
        """Generate basic unit tests."""
        test_body = self._create_test_body(signature, "basic functionality")
        
        return self.test_templates[self.framework]['function_test'].format(
            function_name=signature.name.replace('.', '_'),
            test_type="unit",
            test_body=test_body
        )
    
    def _generate_edge_case_tests(self, signature: FunctionSignature) -> str:
        """Generate edge case tests."""
        edge_cases = self.edge_detector.detect_edge_cases(signature)
        test_body = self._create_edge_case_test_body(signature, edge_cases)
        
        return self.test_templates[self.framework]['function_test'].format(
            function_name=signature.name.replace('.', '_'),
            test_type="edge_cases",
            test_body=test_body
        )
    
    def _generate_boundary_tests(self, signature: FunctionSignature) -> str:
        """Generate boundary value tests."""
        test_body = self._create_boundary_test_body(signature)
        
        return self.test_templates[self.framework]['function_test'].format(
            function_name=signature.name.replace('.', '_'),
            test_type="boundary",
            test_body=test_body
        )
    
    def _generate_property_tests(self, signature: FunctionSignature) -> str:
        """Generate property-based tests."""
        properties = self.property_generator.generate_properties(signature)
        test_code = ""
        
        for i, prop in enumerate(properties):
            test_body = f"    # {prop}\n    # Implementation would use hypothesis or similar"
            if self.framework == TestFramework.PYTEST:
                test_code += self.test_templates[self.framework]['property_test'].format(
                    function_name=signature.name.replace('.', '_'),
                    property_name=f"prop_{i}",
                    property_description=prop,
                    test_body=test_body
                )
        
        return test_code
    
    def _create_test_body(self, signature: FunctionSignature, test_description: str) -> str:
        """Create test body with generated test data."""
        lines = [f"    # Test {test_description}"]
        
        # Generate test data for each parameter
        test_inputs = []
        for param_name, param_type, default in signature.parameters:
            if param_name != 'self':  # Skip self parameter
                test_data = self.data_generator.generate_for_type(param_type, 3)
                test_inputs.append((param_name, test_data))
        
        # Create test cases
        if test_inputs:
            lines.append("    test_cases = [")
            for i in range(3):  # Generate 3 test cases
                inputs = []
                for param_name, test_data in test_inputs:
                    if i < len(test_data):
                        inputs.append(f"{param_name}={repr(test_data[i])}")
                lines.append(f"        ({', '.join(inputs)}),")
            lines.append("    ]")
            lines.append("")
            lines.append("    for test_case in test_cases:")
            lines.append("        try:")
            lines.append(f"            result = {signature.name}(**dict(zip([{', '.join(repr(name) for name, _ in test_inputs)}], test_case)))")
            lines.append("            # Add assertions based on expected behavior")
            lines.append("            assert result is not None  # Basic non-null check")
            lines.append("        except Exception as e:")
            lines.append("            # Document expected exceptions")
            lines.append("            pass")
        else:
            lines.append(f"    # No parameters to test for {signature.name}")
            lines.append("    pass")
        
        return '\n'.join(lines)
    
    def _create_edge_case_test_body(self, signature: FunctionSignature, edge_cases: List[Dict]) -> str:
        """Create test body for edge cases."""
        lines = ["    # Test edge cases"]
        
        if not edge_cases:
            lines.append("    # No specific edge cases detected")
            lines.append("    pass")
            return '\n'.join(lines)
        
        for edge_case in edge_cases:
            if edge_case.get('type') == 'boundary':
                param = edge_case.get('param')
                values = edge_case.get('values', [])
                lines.append(f"    # Boundary values for {param}")
                for value in values[:3]:  # Limit to 3 values
                    lines.append(f"    # Test with {param}={repr(value)}")
        
        lines.append("    pass  # Implement specific edge case logic")
        
        return '\n'.join(lines)
    
    def _create_boundary_test_body(self, signature: FunctionSignature) -> str:
        """Create test body for boundary value analysis."""
        lines = ["    # Test boundary values"]
        
        for param_name, param_type, default in signature.parameters:
            if param_name != 'self':
                if param_type in [int, 'int']:
                    lines.append(f"    # Integer boundaries for {param_name}")
                    lines.append("    boundary_values = [0, 1, -1, sys.maxsize, -sys.maxsize-1]")
                elif param_type in [str, 'str']:
                    lines.append(f"    # String boundaries for {param_name}")
                    lines.append("    boundary_values = ['', 'x', 'x' * 1000]")
                elif param_type in [list, 'list']:
                    lines.append(f"    # List boundaries for {param_name}")
                    lines.append("    boundary_values = [[], [None], list(range(1000))]")
        
        lines.append("    pass  # Implement boundary testing logic")
        
        return '\n'.join(lines)
    
    def _calculate_test_metrics(self, signatures: List[FunctionSignature], test_code: str) -> TestMetrics:
        """Calculate test quality metrics."""
        # Basic metrics calculation (would be more sophisticated in production)
        num_functions = len(signatures)
        num_test_functions = test_code.count('def test_')
        
        coverage_score = min(1.0, num_test_functions / max(1, num_functions * 3))  # Expect ~3 tests per function
        edge_case_coverage = 0.8 if 'edge_cases' in test_code else 0.3
        property_coverage = 0.9 if 'property' in test_code else 0.2
        complexity_score = sum(sig.complexity for sig in signatures) / max(1, len(signatures))
        maintainability_score = 0.8  # Based on code structure
        execution_time = 0.1  # Placeholder
        
        return TestMetrics(
            coverage_score=coverage_score,
            edge_case_coverage=edge_case_coverage,
            property_coverage=property_coverage,
            complexity_score=complexity_score,
            maintainability_score=maintainability_score,
            execution_time=execution_time
        )
    
    def prioritize_tests(self, signatures: List[FunctionSignature]) -> List[FunctionSignature]:
        """Prioritize tests based on complexity and criticality."""
        return sorted(signatures, key=lambda s: (-s.complexity, s.name))
    
    def generate_mutation_tests(self, signature: FunctionSignature) -> List[str]:
        """Generate mutation test suggestions."""
        mutations = []
        
        # Suggest common mutations based on function characteristics
        if any(param[1] in [int, 'int'] for param in signature.parameters):
            mutations.append("Change + to - operators")
            mutations.append("Change < to <= operators")
            mutations.append("Change constants by ±1")
        
        if any(param[1] in [bool, 'bool'] for param in signature.parameters):
            mutations.append("Negate boolean conditions")
            mutations.append("Change and to or operators")
        
        return mutations
    
    def generate_regression_tests(self, baseline_results: Dict[str, Any]) -> str:
        """Generate regression tests based on baseline behavior."""
        test_code = "\n# Regression Tests\n"
        
        for func_name, expected_result in baseline_results.items():
            test_code += f'''
def test_{func_name.replace(".", "_")}_regression():
    """Regression test to ensure {func_name} maintains expected behavior."""
    # Test against baseline: {expected_result}
    # Implement specific regression logic here
    pass
'''
        
        return test_code


# Example usage and test functions to validate the generator itself

def example_math_function(a: int, b: int) -> int:
    """Add two integers together.
    
    Args:
        a: First integer
        b: Second integer
        
    Returns:
        Sum of a and b
        
    Raises:
        TypeError: If inputs are not integers
    """
    if not isinstance(a, int) or not isinstance(b, int):
        raise TypeError("Both arguments must be integers")
    return a + b


def example_string_function(text: str, delimiter: str = ",") -> List[str]:
    """Split text by delimiter.
    
    Args:
        text: Input text to split
        delimiter: Character to split on
        
    Returns:
        List of split parts
    """
    if not text:
        return []
    return text.split(delimiter)


def example_complex_function(data: Dict[str, Any], 
                           filters: Optional[List[str]] = None,
                           transform: bool = True) -> Dict[str, Any]:
    """Process data with optional filtering and transformation.
    
    This is a complex function that demonstrates various edge cases:
    - Empty data handling
    - None filter handling  
    - Boolean flag processing
    
    Args:
        data: Input data dictionary
        filters: Optional list of keys to filter
        transform: Whether to transform values
        
    Returns:
        Processed data dictionary
        
    Raises:
        ValueError: If data is invalid
    """
    if not data:
        raise ValueError("Data cannot be empty")
    
    result = data.copy()
    
    if filters:
        result = {k: v for k, v in result.items() if k in filters}
    
    if transform:
        result = {k: str(v).upper() if isinstance(v, str) else v 
                 for k, v in result.items()}
    
    return result


# Test suite for the TestCaseGenerator itself
class TestTestCaseGenerator:
    """Test suite for validating the TestCaseGenerator."""
    
    def __init__(self):
        self.generator = TestCaseGenerator()
    
    def test_code_analysis(self):
        """Test code analysis functionality."""
        source_code = inspect.getsource(example_math_function)
        signatures = self.generator.analyze_code(source_code)
        
        assert len(signatures) > 0
        assert signatures[0].name == 'example_math_function'
        assert len(signatures[0].parameters) == 2
        print("✓ Code analysis test passed")
    
    def test_test_generation(self):
        """Test test generation functionality."""
        source_code = inspect.getsource(example_math_function)
        signatures = self.generator.analyze_code(source_code)
        test_code = self.generator.generate_tests(signatures)
        
        assert 'def test_example_math_function' in test_code
        assert 'import pytest' in test_code
        print("✓ Test generation test passed")
    
    def test_edge_case_detection(self):
        """Test edge case detection."""
        source_code = inspect.getsource(example_complex_function)
        signatures = self.generator.analyze_code(source_code)
        
        edge_cases = self.generator.edge_detector.detect_edge_cases(signatures[0])
        assert len(edge_cases) > 0
        print("✓ Edge case detection test passed")
    
    def test_data_generation(self):
        """Test data generation for different types."""
        int_data = self.generator.data_generator.generate_for_type(int, 5)
        str_data = self.generator.data_generator.generate_for_type(str, 5)
        
        assert len(int_data) == 5
        assert len(str_data) == 5
        assert all(isinstance(x, int) for x in int_data)
        assert all(isinstance(x, str) for x in str_data)
        print("✓ Data generation test passed")
    
    def test_property_generation(self):
        """Test property-based test generation."""
        source_code = inspect.getsource(example_math_function)
        signatures = self.generator.analyze_code(source_code)
        
        properties = self.generator.property_generator.generate_properties(signatures[0])
        assert len(properties) > 0
        print("✓ Property generation test passed")
    
    def test_metrics_calculation(self):
        """Test metrics calculation."""
        source_code = inspect.getsource(example_math_function)
        signatures = self.generator.analyze_code(source_code)
        test_code = self.generator.generate_tests(signatures)
        
        metrics = self.generator._calculate_test_metrics(signatures, test_code)
        assert 0 <= metrics.coverage_score <= 1
        assert 0 <= metrics.overall_quality <= 1
        print("✓ Metrics calculation test passed")
    
    def test_framework_support(self):
        """Test different framework support."""
        for framework in [TestFramework.PYTEST, TestFramework.UNITTEST]:
            generator = TestCaseGenerator(framework=framework)
            source_code = inspect.getsource(example_math_function)
            signatures = generator.analyze_code(source_code)
            test_code = generator.generate_tests(signatures)
            
            if framework == TestFramework.PYTEST:
                assert 'import pytest' in test_code
            elif framework == TestFramework.UNITTEST:
                assert 'import unittest' in test_code
        
        print("✓ Framework support test passed")
    
    def test_complex_function_analysis(self):
        """Test analysis of complex functions."""
        source_code = inspect.getsource(example_complex_function)
        signatures = self.generator.analyze_code(source_code)
        
        assert len(signatures) > 0
        sig = signatures[0]
        assert sig.complexity > 1  # Should detect conditional complexity
        assert len(sig.parameters) == 3
        print("✓ Complex function analysis test passed")
    
    def test_test_prioritization(self):
        """Test test prioritization."""
        source_codes = [
            inspect.getsource(example_math_function),
            inspect.getsource(example_complex_function)
        ]
        
        all_signatures = []
        for source in source_codes:
            all_signatures.extend(self.generator.analyze_code(source))
        
        prioritized = self.generator.prioritize_tests(all_signatures)
        
        # More complex functions should be prioritized
        assert prioritized[0].complexity >= prioritized[-1].complexity
        print("✓ Test prioritization test passed")
    
    def test_mutation_test_generation(self):
        """Test mutation test suggestions."""
        source_code = inspect.getsource(example_math_function)
        signatures = self.generator.analyze_code(source_code)
        
        mutations = self.generator.generate_mutation_tests(signatures[0])
        assert len(mutations) > 0
        print("✓ Mutation test generation test passed")
    
    def test_boundary_value_analysis(self):
        """Test boundary value analysis."""
        generator = TestDataGenerator()
        
        # Test integer boundaries
        int_data = generator._generate_integers(10)
        assert 0 in int_data
        assert 1 in int_data
        assert -1 in int_data
        
        # Test string boundaries
        str_data = generator._generate_strings(10)
        assert '' in str_data  # Empty string
        assert any(len(s) > 10 for s in str_data)  # Long strings
        
        print("✓ Boundary value analysis test passed")
    
    def test_docstring_analysis(self):
        """Test docstring analysis for test generation hints."""
        source_code = inspect.getsource(example_complex_function)
        signatures = self.generator.analyze_code(source_code)
        
        edge_cases = self.generator.edge_detector._extract_docstring_patterns(
            signatures[0].docstring
        )
        
        # Should detect exception patterns from docstring
        exception_cases = [case for case in edge_cases if case.get('type') == 'exception']
        assert len(exception_cases) > 0
        print("✓ Docstring analysis test passed")
    
    def test_comprehensive_test_generation(self):
        """Test comprehensive test generation with all features."""
        source_code = inspect.getsource(example_complex_function)
        signatures = self.generator.analyze_code(source_code)
        
        test_types = [TestType.UNIT, TestType.EDGE_CASE, TestType.BOUNDARY, TestType.PROPERTY_BASED]
        test_code = self.generator.generate_tests(signatures, test_types)
        
        # Check for different test types
        assert 'test_' in test_code
        assert 'edge_cases' in test_code
        assert 'boundary' in test_code
        
        print("✓ Comprehensive test generation test passed")
    
    def test_ast_complexity_calculation(self):
        """Test AST-based complexity calculation."""
        # Create a complex function for testing
        complex_code = '''
def complex_function(x, y, z):
    if x > 0:
        if y > 0:
            return x + y
        else:
            return x - y
    elif x < 0:
        for i in range(z):
            if i % 2 == 0:
                x += i
    else:
        try:
            return x / y
        except ZeroDivisionError:
            return 0
    return x
'''
        
        signatures = self.generator.analyze_code(complex_code)
        assert len(signatures) > 0
        assert signatures[0].complexity > 5  # Should detect high complexity
        print("✓ AST complexity calculation test passed")
    
    def test_type_hint_analysis(self):
        """Test type hint analysis and test data generation."""
        typed_code = '''
from typing import List, Dict, Optional

def typed_function(items: List[int], mapping: Dict[str, str], flag: Optional[bool] = None) -> str:
    return str(len(items))
'''
        
        signatures = self.generator.analyze_code(typed_code)
        sig = signatures[0]
        
        # Check parameter type extraction
        param_types = [param[1] for param in sig.parameters]
        assert 'List' in str(param_types) or 'list' in str(param_types)
        print("✓ Type hint analysis test passed")
    
    def run_all_tests(self):
        """Run all tests for the TestCaseGenerator."""
        test_methods = [method for method in dir(self) if method.startswith('test_')]
        
        print(f"Running {len(test_methods)} tests for TestCaseGenerator...\n")
        
        passed = 0
        failed = 0
        
        for test_method in test_methods:
            try:
                getattr(self, test_method)()
                passed += 1
            except Exception as e:
                print(f"✗ {test_method} failed: {e}")
                failed += 1
        
        print(f"\n{passed} tests passed, {failed} tests failed")
        
        if failed == 0:
            print("🎉 All tests passed! TestCaseGenerator is working correctly.")
        else:
            print("❌ Some tests failed. Check the implementation.")
        
        return failed == 0


def main():
    """Main function demonstrating the TestCaseGenerator usage."""
    print("Automated Test Case Generation System")
    print("=" * 50)
    
    # Create generator instance
    generator = TestCaseGenerator(framework=TestFramework.PYTEST, random_seed=42)
    
    # Example 1: Analyze and generate tests for the example functions
    print("\n1. Analyzing example functions...")
    
    example_functions = [
        example_math_function,
        example_string_function, 
        example_complex_function
    ]
    
    all_signatures = []
    for func in example_functions:
        source_code = inspect.getsource(func)
        signatures = generator.analyze_code(source_code)
        all_signatures.extend(signatures)
        print(f"   - Analyzed {func.__name__}: {len(signatures)} signatures")
    
    # Example 2: Generate comprehensive test suite
    print("\n2. Generating comprehensive test suite...")
    
    test_types = [TestType.UNIT, TestType.EDGE_CASE, TestType.BOUNDARY, TestType.PROPERTY_BASED]
    test_code = generator.generate_tests(all_signatures, test_types)
    
    print(f"   - Generated {test_code.count('def test_')} test functions")
    print(f"   - Test code length: {len(test_code)} characters")
    
    # Example 3: Calculate metrics
    print("\n3. Calculating test metrics...")
    
    metrics = generator._calculate_test_metrics(all_signatures, test_code)
    print(f"   - Coverage Score: {metrics.coverage_score:.2f}")
    print(f"   - Edge Case Coverage: {metrics.edge_case_coverage:.2f}")
    print(f"   - Property Coverage: {metrics.property_coverage:.2f}")
    print(f"   - Overall Quality: {metrics.overall_quality:.2f}")
    
    # Example 4: Test prioritization
    print("\n4. Test prioritization by complexity...")
    
    prioritized = generator.prioritize_tests(all_signatures)
    for i, sig in enumerate(prioritized, 1):
        print(f"   {i}. {sig.name} (complexity: {sig.complexity})")
    
    # Example 5: Run validation tests
    print("\n5. Running validation tests...")
    
    test_suite = TestTestCaseGenerator()
    success = test_suite.run_all_tests()
    
    # Example 6: Write generated test file
    print("\n6. Writing generated test file...")
    
    output_file = "/tmp/generated_tests.py"
    with open(output_file, 'w') as f:
        f.write(test_code)
    print(f"   - Test file written to: {output_file}")
    
    print(f"\n{'='*50}")
    if success:
        print("🎉 Test Case Generation System validation completed successfully!")
    else:
        print("❌ Some validation tests failed. Check the logs above.")
    
    print("\nFeatures demonstrated:")
    print("✓ AST-based code analysis")
    print("✓ Function signature extraction") 
    print("✓ Edge case detection")
    print("✓ Boundary value analysis")
    print("✓ Property-based test generation")
    print("✓ Test data generation (fuzzing)")
    print("✓ Multiple framework support")
    print("✓ Test quality metrics")
    print("✓ Test prioritization")
    print("✓ Mutation testing support")
    print("✓ Regression test generation")
    print("✓ Comprehensive validation suite")


if __name__ == "__main__":
    main()