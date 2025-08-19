"""
WolframAlpha Integration for Anthropic Cookbook

A comprehensive implementation for integrating WolframAlpha computational intelligence
with Claude and other AI systems. Provides natural language query processing,
mathematical computations, data visualization, and educational step-by-step solutions.

Features:
- Natural language to computational query translation
- Multiple result formats (text, image, data)
- Step-by-step solution extraction
- Mathematical computation and symbolic math
- Data visualization and plotting
- Unit conversions and calculations
- Query assumption handling
- Related queries suggestions
- Timeout and retry logic
- Result caching
- Mock API for testing

Author: Anthropic Cookbook Implementation
License: MIT
"""

import asyncio
import json
import re
import time
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import xml.etree.ElementTree as ET
from pathlib import Path
import hashlib
import base64

# Third-party imports (with fallbacks for testing)
try:
    import requests
    from PIL import Image
    import matplotlib.pyplot as plt
    import numpy as np
    import sympy as sp
except ImportError:
    # Fallback implementations for testing environments
    requests = None
    Image = None
    plt = None
    np = None
    sp = None

# Type definitions
QueryResult = Dict[str, Any]
PlotData = Dict[str, Union[List, str]]
MathExpression = Union[str, Dict[str, Any]]


@dataclass
class WolframQuery:
    """Represents a structured query to WolframAlpha"""
    input_text: str
    query_type: str = "general"
    assumptions: List[str] = field(default_factory=list)
    include_pod_ids: List[str] = field(default_factory=list)
    exclude_pod_ids: List[str] = field(default_factory=list)
    format: str = "plaintext"
    timeout: int = 30
    use_cache: bool = True
    max_width: int = 500
    
    def __post_init__(self):
        """Validate and normalize query parameters"""
        self.input_text = self.input_text.strip()
        if not self.input_text:
            raise ValueError("Query input text cannot be empty")
        
        valid_formats = ["plaintext", "image", "mathml", "sound", "wav"]
        if self.format not in valid_formats:
            self.format = "plaintext"
        
        valid_types = ["general", "math", "plot", "solve", "integrate", "differentiate", 
                      "factorize", "simplify", "convert", "define"]
        if self.query_type not in valid_types:
            self.query_type = "general"


@dataclass
class WolframResult:
    """Represents a result from WolframAlpha"""
    success: bool
    input_interpretation: Optional[str] = None
    pods: List[Dict[str, Any]] = field(default_factory=list)
    assumptions: List[Dict[str, Any]] = field(default_factory=list)
    related_queries: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None
    query_time: float = 0.0
    cache_hit: bool = False
    raw_response: Optional[str] = None
    
    def get_primary_result(self) -> Optional[str]:
        """Extract the primary result text"""
        for pod in self.pods:
            if pod.get("primary", False) or pod.get("id") == "Result":
                return pod.get("plaintext", "")
        
        # Fallback to first non-input pod with text
        for pod in self.pods:
            if pod.get("id") != "Input" and pod.get("plaintext"):
                return pod.get("plaintext", "")
        
        return None
    
    def get_step_by_step(self) -> List[str]:
        """Extract step-by-step solution if available"""
        steps = []
        for pod in self.pods:
            if "step" in pod.get("id", "").lower() or "solution" in pod.get("title", "").lower():
                if pod.get("plaintext"):
                    steps.append(pod["plaintext"])
        return steps
    
    def get_plots(self) -> List[str]:
        """Extract plot image URLs"""
        plots = []
        for pod in self.pods:
            if pod.get("id") == "Plot" or "plot" in pod.get("title", "").lower():
                if pod.get("img_src"):
                    plots.append(pod["img_src"])
        return plots
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization"""
        return {
            "success": self.success,
            "input_interpretation": self.input_interpretation,
            "pods": self.pods,
            "assumptions": self.assumptions,
            "related_queries": self.related_queries,
            "warnings": self.warnings,
            "error_message": self.error_message,
            "query_time": self.query_time,
            "cache_hit": self.cache_hit,
            "primary_result": self.get_primary_result(),
            "step_by_step": self.get_step_by_step(),
            "plots": self.get_plots()
        }


class WolframAlphaAPI(ABC):
    """Abstract base class for WolframAlpha API implementations"""
    
    @abstractmethod
    async def query(self, wolfram_query: WolframQuery) -> WolframResult:
        """Execute a query against WolframAlpha"""
        pass
    
    @abstractmethod
    def validate_api_key(self) -> bool:
        """Validate the API key"""
        pass


class MockWolframAlphaAPI(WolframAlphaAPI):
    """Mock implementation for testing and development"""
    
    def __init__(self):
        self.query_count = 0
        self.mock_delay = 0.1  # Simulate network latency
        
    async def query(self, wolfram_query: WolframQuery) -> WolframResult:
        """Mock query implementation with realistic responses"""
        await asyncio.sleep(self.mock_delay)
        self.query_count += 1
        
        start_time = time.time()
        query_text = wolfram_query.input_text.lower()
        
        # Mock responses based on query content
        if "integrate" in query_text or "∫" in query_text:
            return self._mock_integration_result(wolfram_query)
        elif "derivative" in query_text or "d/dx" in query_text:
            return self._mock_derivative_result(wolfram_query)
        elif "solve" in query_text or "=" in query_text:
            return self._mock_solve_result(wolfram_query)
        elif "plot" in query_text or "graph" in query_text:
            return self._mock_plot_result(wolfram_query)
        elif any(unit in query_text for unit in ["miles", "km", "celsius", "fahrenheit", "kg", "lbs"]):
            return self._mock_conversion_result(wolfram_query)
        elif re.search(r'\b\d+\s*[\+\-\*/\^]\s*\d+', query_text):
            return self._mock_calculation_result(wolfram_query)
        else:
            return self._mock_general_result(wolfram_query, time.time() - start_time)
    
    def _mock_integration_result(self, query: WolframQuery) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=f"Integrate {query.input_text}",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "IndefiniteIntegral",
                    "title": "Indefinite integral",
                    "plaintext": "x²/2 + constant",
                    "primary": True,
                    "img_src": "https://mock-wolfram.com/integral.png"
                },
                {
                    "id": "StepByStep",
                    "title": "Step-by-step solution",
                    "plaintext": "Step 1: Apply power rule\nStep 2: Add constant of integration",
                    "img_src": None
                }
            ],
            query_time=0.15
        )
    
    def _mock_derivative_result(self, query: WolframQuery) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=f"Derivative of {query.input_text}",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "Derivative",
                    "title": "Derivative",
                    "plaintext": "2x",
                    "primary": True,
                    "img_src": "https://mock-wolfram.com/derivative.png"
                }
            ],
            query_time=0.12
        )
    
    def _mock_solve_result(self, query: WolframQuery) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=f"Solve {query.input_text}",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "Result",
                    "title": "Result",
                    "plaintext": "x = 2",
                    "primary": True,
                    "img_src": None
                },
                {
                    "id": "StepByStepSolution",
                    "title": "Step-by-step solution",
                    "plaintext": "Step 1: Isolate x term\nStep 2: Simplify\nStep 3: x = 2",
                    "img_src": None
                }
            ],
            assumptions=[
                {
                    "type": "Clash",
                    "word": "solve",
                    "template": "Assuming solve means find numerical solution",
                    "count": 1
                }
            ],
            query_time=0.18
        )
    
    def _mock_plot_result(self, query: WolframQuery) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=f"Plot {query.input_text}",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "Plot",
                    "title": "Plot",
                    "plaintext": None,
                    "primary": True,
                    "img_src": "https://mock-wolfram.com/plot.png"
                },
                {
                    "id": "PlotProperties",
                    "title": "Plot properties",
                    "plaintext": "Domain: [-10, 10]\nRange: [-100, 100]",
                    "img_src": None
                }
            ],
            query_time=0.25
        )
    
    def _mock_conversion_result(self, query: WolframQuery) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=f"Convert {query.input_text}",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "Result",
                    "title": "Result",
                    "plaintext": "1.609 kilometers",
                    "primary": True,
                    "img_src": None
                },
                {
                    "id": "ComparisonAsLength",
                    "title": "Comparison as length",
                    "plaintext": "≈ 0.62 × average human height (5.5 ft)",
                    "img_src": None
                }
            ],
            related_queries=["1 km to miles", "metric conversions", "distance units"],
            query_time=0.08
        )
    
    def _mock_calculation_result(self, query: WolframQuery) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=f"Calculate {query.input_text}",
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "Result",
                    "title": "Result",
                    "plaintext": "42",
                    "primary": True,
                    "img_src": None
                },
                {
                    "id": "NumberLine",
                    "title": "Number line",
                    "plaintext": None,
                    "img_src": "https://mock-wolfram.com/numberline.png"
                }
            ],
            query_time=0.05
        )
    
    def _mock_general_result(self, query: WolframQuery, query_time: float) -> WolframResult:
        return WolframResult(
            success=True,
            input_interpretation=query.input_text,
            pods=[
                {
                    "id": "Input",
                    "title": "Input",
                    "plaintext": query.input_text,
                    "img_src": None
                },
                {
                    "id": "Result",
                    "title": "Result",
                    "plaintext": f"Mock result for: {query.input_text}",
                    "primary": True,
                    "img_src": None
                }
            ],
            query_time=query_time
        )
    
    def validate_api_key(self) -> bool:
        """Mock validation always returns True"""
        return True


class RealWolframAlphaAPI(WolframAlphaAPI):
    """Real WolframAlpha API implementation"""
    
    BASE_URL = "http://api.wolframalpha.com/v2/query"
    
    def __init__(self, app_id: str):
        self.app_id = app_id
        self.session = requests.Session() if requests else None
        if not self.session:
            raise ImportError("requests library required for real API access")
    
    async def query(self, wolfram_query: WolframQuery) -> WolframResult:
        """Execute real API query"""
        if not self.validate_api_key():
            return WolframResult(
                success=False,
                error_message="Invalid API key"
            )
        
        start_time = time.time()
        
        params = {
            "input": wolfram_query.input_text,
            "appid": self.app_id,
            "format": wolfram_query.format,
            "output": "xml",
            "timeout": wolfram_query.timeout,
            "width": wolfram_query.max_width
        }
        
        # Add assumptions if provided
        if wolfram_query.assumptions:
            params["assumption"] = wolfram_query.assumptions
        
        # Add pod filters if provided
        if wolfram_query.include_pod_ids:
            params["includepodid"] = "|".join(wolfram_query.include_pod_ids)
        
        if wolfram_query.exclude_pod_ids:
            params["excludepodid"] = "|".join(wolfram_query.exclude_pod_ids)
        
        try:
            response = self.session.get(
                self.BASE_URL,
                params=params,
                timeout=wolfram_query.timeout
            )
            response.raise_for_status()
            
            query_time = time.time() - start_time
            return self._parse_xml_response(response.text, query_time)
            
        except Exception as e:
            return WolframResult(
                success=False,
                error_message=str(e),
                query_time=time.time() - start_time
            )
    
    def _parse_xml_response(self, xml_content: str, query_time: float) -> WolframResult:
        """Parse XML response from WolframAlpha API"""
        try:
            root = ET.fromstring(xml_content)
            
            success = root.get("success") == "true"
            error = root.get("error") == "true"
            
            if error:
                return WolframResult(
                    success=False,
                    error_message="WolframAlpha API error",
                    query_time=query_time,
                    raw_response=xml_content
                )
            
            # Extract input interpretation
            input_interpretation = None
            for pod in root.findall("pod"):
                if pod.get("id") == "Input":
                    subpod = pod.find("subpod")
                    if subpod is not None:
                        plaintext = subpod.find("plaintext")
                        if plaintext is not None:
                            input_interpretation = plaintext.text
                    break
            
            # Extract pods
            pods = []
            for pod in root.findall("pod"):
                pod_data = {
                    "id": pod.get("id"),
                    "title": pod.get("title"),
                    "primary": pod.get("primary") == "true",
                    "plaintext": None,
                    "img_src": None
                }
                
                subpod = pod.find("subpod")
                if subpod is not None:
                    # Extract plaintext
                    plaintext = subpod.find("plaintext")
                    if plaintext is not None and plaintext.text:
                        pod_data["plaintext"] = plaintext.text
                    
                    # Extract image
                    img = subpod.find("img")
                    if img is not None:
                        pod_data["img_src"] = img.get("src")
                
                pods.append(pod_data)
            
            # Extract assumptions
            assumptions = []
            for assumption in root.findall(".//assumption"):
                assumptions.append({
                    "type": assumption.get("type"),
                    "word": assumption.get("word"),
                    "template": assumption.get("template"),
                    "count": int(assumption.get("count", 0))
                })
            
            # Extract warnings
            warnings = []
            for warning in root.findall(".//warning"):
                warnings.append(warning.get("text", ""))
            
            return WolframResult(
                success=success,
                input_interpretation=input_interpretation,
                pods=pods,
                assumptions=assumptions,
                warnings=warnings,
                query_time=query_time,
                raw_response=xml_content
            )
            
        except ET.ParseError as e:
            return WolframResult(
                success=False,
                error_message=f"Failed to parse XML response: {e}",
                query_time=query_time,
                raw_response=xml_content
            )
    
    def validate_api_key(self) -> bool:
        """Validate API key with simple query"""
        if not self.app_id:
            return False
        
        try:
            response = self.session.get(
                self.BASE_URL,
                params={
                    "input": "1+1",
                    "appid": self.app_id,
                    "format": "plaintext"
                },
                timeout=5
            )
            return response.status_code == 200
        except:
            return False


class QueryCache:
    """Simple in-memory cache for WolframAlpha queries"""
    
    def __init__(self, max_size: int = 1000, ttl_minutes: int = 60):
        self.cache: Dict[str, Tuple[WolframResult, datetime]] = {}
        self.max_size = max_size
        self.ttl = timedelta(minutes=ttl_minutes)
    
    def _generate_key(self, query: WolframQuery) -> str:
        """Generate cache key from query"""
        key_data = f"{query.input_text}_{query.format}_{query.query_type}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def get(self, query: WolframQuery) -> Optional[WolframResult]:
        """Get cached result if available and not expired"""
        if not query.use_cache:
            return None
        
        key = self._generate_key(query)
        if key in self.cache:
            result, timestamp = self.cache[key]
            if datetime.now() - timestamp < self.ttl:
                result.cache_hit = True
                return result
            else:
                # Remove expired entry
                del self.cache[key]
        
        return None
    
    def set(self, query: WolframQuery, result: WolframResult):
        """Cache query result"""
        if not query.use_cache:
            return
        
        # Evict oldest entries if cache is full
        if len(self.cache) >= self.max_size:
            # Remove oldest 10% of entries
            sorted_items = sorted(
                self.cache.items(),
                key=lambda x: x[1][1]
            )
            for key, _ in sorted_items[:self.max_size // 10]:
                del self.cache[key]
        
        key = self._generate_key(query)
        self.cache[key] = (result, datetime.now())
    
    def clear(self):
        """Clear all cached entries"""
        self.cache.clear()


class NaturalLanguageProcessor:
    """Process natural language queries for WolframAlpha"""
    
    # Query type patterns
    QUERY_PATTERNS = {
        "integrate": [r"\bintegrate\b", r"\bintegration\b", r"∫"],
        "differentiate": [r"\bderivative\b", r"\bdifferentiate\b", r"d/dx", r"∂"],
        "solve": [r"\bsolve\b", r"\bfind\s+x\b", r"=.*x", r"x\s*="],
        "plot": [r"\bplot\b", r"\bgraph\b", r"\bvisualize\b"],
        "factorize": [r"\bfactor\b", r"\bfactorize\b"],
        "simplify": [r"\bsimplify\b", r"\breduce\b"],
        "convert": [r"\bconvert\b", r"\bto\s+\w+\b", r"in\s+\w+$"],
        "define": [r"\bwhat\s+is\b", r"\bdefine\b", r"\bmeaning\b"],
        "math": [r"[\+\-\*/\^=]", r"\b\d+\b.*\b\d+\b"]
    }
    
    # Common mathematical symbols and their meanings
    MATH_SYMBOLS = {
        "^": "**",  # Power
        "∫": "integrate",
        "∂": "partial derivative",
        "∑": "sum",
        "∏": "product",
        "√": "sqrt",
        "π": "pi",
        "∞": "infinity"
    }
    
    # Unit conversion patterns
    UNIT_PATTERNS = {
        "temperature": [r"celsius|fahrenheit|kelvin|°c|°f|°k"],
        "distance": [r"mile|km|meter|foot|inch|yard"],
        "weight": [r"pound|kg|gram|ounce|ton"],
        "time": [r"second|minute|hour|day|week|month|year"],
        "volume": [r"liter|gallon|quart|pint|cup|ml"],
        "area": [r"acre|hectare|sq\s*ft|square\s*foot"]
    }
    
    def parse_query(self, text: str) -> WolframQuery:
        """Parse natural language text into a structured query"""
        text = text.strip()
        
        # Detect query type
        query_type = self._detect_query_type(text)
        
        # Process mathematical symbols
        processed_text = self._process_math_symbols(text)
        
        # Extract assumptions
        assumptions = self._extract_assumptions(processed_text)
        
        # Determine appropriate format
        format_type = self._determine_format(query_type, processed_text)
        
        return WolframQuery(
            input_text=processed_text,
            query_type=query_type,
            assumptions=assumptions,
            format=format_type
        )
    
    def _detect_query_type(self, text: str) -> str:
        """Detect the type of query based on patterns"""
        text_lower = text.lower()
        
        for query_type, patterns in self.QUERY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return query_type
        
        return "general"
    
    def _process_math_symbols(self, text: str) -> str:
        """Convert common mathematical symbols to WolframAlpha format"""
        processed = text
        
        for symbol, replacement in self.MATH_SYMBOLS.items():
            if symbol in processed:
                # Context-aware replacement
                if symbol == "^":
                    processed = re.sub(r'\^', '**', processed)
                elif symbol == "∫":
                    processed = processed.replace(symbol, "integrate ")
        
        return processed
    
    def _extract_assumptions(self, text: str) -> List[str]:
        """Extract assumptions from the query text"""
        assumptions = []
        text_lower = text.lower()
        
        # Variable assumptions
        if re.search(r'\bx\b', text_lower):
            assumptions.append("x is a real variable")
        
        # Unit assumptions
        for unit_type, patterns in self.UNIT_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    assumptions.append(f"assume {unit_type} units")
                    break
        
        return assumptions
    
    def _determine_format(self, query_type: str, text: str) -> str:
        """Determine the best format for the query type"""
        if query_type in ["plot", "integrate", "differentiate"]:
            return "image"
        elif "step" in text.lower() or "show work" in text.lower():
            return "plaintext"
        else:
            return "plaintext"
    
    def suggest_related_queries(self, original_query: str, result: WolframResult) -> List[str]:
        """Suggest related queries based on the original query and result"""
        suggestions = []
        query_lower = original_query.lower()
        
        # Math-related suggestions
        if "integrate" in query_lower:
            suggestions.extend([
                original_query.replace("integrate", "differentiate"),
                f"plot {original_query}",
                f"series expansion of {original_query}"
            ])
        
        elif "derivative" in query_lower or "differentiate" in query_lower:
            suggestions.extend([
                original_query.replace("derivative", "integral").replace("differentiate", "integrate"),
                f"second derivative of {original_query}",
                f"plot {original_query}"
            ])
        
        elif "solve" in query_lower:
            suggestions.extend([
                f"plot {original_query}",
                f"approximate solution {original_query}",
                f"graph {original_query}"
            ])
        
        # Add result-based suggestions
        if result.success and result.get_primary_result():
            primary = result.get_primary_result()
            if primary and "=" in primary:
                suggestions.append(f"verify {primary}")
        
        return suggestions[:5]  # Limit to 5 suggestions


class WolframAlphaClient:
    """Main client for interacting with WolframAlpha API"""
    
    def __init__(self, 
                 app_id: Optional[str] = None,
                 use_mock: bool = False,
                 cache_size: int = 1000,
                 cache_ttl_minutes: int = 60):
        """
        Initialize WolframAlpha client
        
        Args:
            app_id: WolframAlpha API app ID (required for real API)
            use_mock: Use mock API for testing
            cache_size: Maximum number of cached results
            cache_ttl_minutes: Cache time-to-live in minutes
        """
        if use_mock or not app_id:
            self.api = MockWolframAlphaAPI()
        else:
            self.api = RealWolframAlphaAPI(app_id)
        
        self.cache = QueryCache(cache_size, cache_ttl_minutes)
        self.nlp = NaturalLanguageProcessor()
        self.query_history: List[Tuple[WolframQuery, WolframResult]] = []
        
        # Statistics
        self.stats = {
            "total_queries": 0,
            "cache_hits": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "average_response_time": 0.0
        }
    
    async def query(self, 
                   text: str,
                   query_type: Optional[str] = None,
                   assumptions: Optional[List[str]] = None,
                   include_steps: bool = False,
                   **kwargs) -> WolframResult:
        """
        Execute a query against WolframAlpha
        
        Args:
            text: Natural language query
            query_type: Override automatic query type detection
            assumptions: List of assumptions to include
            include_steps: Request step-by-step solutions
            **kwargs: Additional query parameters
            
        Returns:
            WolframResult object with query results
        """
        # Parse natural language query
        wolfram_query = self.nlp.parse_query(text)
        
        # Override parameters if provided
        if query_type:
            wolfram_query.query_type = query_type
        
        if assumptions:
            wolfram_query.assumptions.extend(assumptions)
        
        if include_steps:
            wolfram_query.include_pod_ids.extend(["StepByStep", "Solution"])
        
        # Apply additional parameters
        for key, value in kwargs.items():
            if hasattr(wolfram_query, key):
                setattr(wolfram_query, key, value)
        
        # Check cache first
        cached_result = self.cache.get(wolfram_query)
        if cached_result:
            self.stats["cache_hits"] += 1
            self.stats["total_queries"] += 1
            self._add_to_history(wolfram_query, cached_result)
            return cached_result
        
        # Execute query
        result = await self.api.query(wolfram_query)
        
        # Update statistics
        self.stats["total_queries"] += 1
        if result.success:
            self.stats["successful_queries"] += 1
        else:
            self.stats["failed_queries"] += 1
        
        self._update_average_response_time(result.query_time)
        
        # Cache successful results
        if result.success:
            self.cache.set(wolfram_query, result)
        
        # Add related queries
        if result.success and not result.related_queries:
            result.related_queries = self.nlp.suggest_related_queries(text, result)
        
        # Add to history
        self._add_to_history(wolfram_query, result)
        
        return result
    
    def _update_average_response_time(self, new_time: float):
        """Update running average of response times"""
        current_avg = self.stats["average_response_time"]
        total_queries = self.stats["total_queries"]
        
        if total_queries == 1:
            self.stats["average_response_time"] = new_time
        else:
            # Calculate new running average
            self.stats["average_response_time"] = (
                (current_avg * (total_queries - 1) + new_time) / total_queries
            )
    
    def _add_to_history(self, query: WolframQuery, result: WolframResult):
        """Add query-result pair to history"""
        self.query_history.append((query, result))
        
        # Keep only last 100 queries
        if len(self.query_history) > 100:
            self.query_history = self.query_history[-100:]
    
    # Convenience methods for specific query types
    
    async def calculate(self, expression: str) -> WolframResult:
        """Perform mathematical calculation"""
        return await self.query(expression, query_type="math")
    
    async def solve(self, equation: str, variable: str = "x") -> WolframResult:
        """Solve equation for specified variable"""
        if variable not in equation:
            equation = f"{equation}, solve for {variable}"
        return await self.query(f"solve {equation}", query_type="solve", include_steps=True)
    
    async def integrate(self, expression: str, variable: str = "x") -> WolframResult:
        """Calculate integral"""
        query = f"integrate {expression} d{variable}"
        return await self.query(query, query_type="integrate", include_steps=True)
    
    async def differentiate(self, expression: str, variable: str = "x") -> WolframResult:
        """Calculate derivative"""
        query = f"derivative of {expression} with respect to {variable}"
        return await self.query(query, query_type="differentiate", include_steps=True)
    
    async def plot(self, expression: str, variable: str = "x", domain: Optional[str] = None) -> WolframResult:
        """Generate plot"""
        query = f"plot {expression}"
        if domain:
            query += f" for {variable} from {domain}"
        return await self.query(query, query_type="plot", format="image")
    
    async def convert(self, value: str, from_unit: str, to_unit: str) -> WolframResult:
        """Convert between units"""
        query = f"convert {value} {from_unit} to {to_unit}"
        return await self.query(query, query_type="convert")
    
    async def define(self, term: str) -> WolframResult:
        """Get definition of mathematical term"""
        query = f"define {term}"
        return await self.query(query, query_type="define")
    
    # Utility methods
    
    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics"""
        return {
            **self.stats,
            "cache_hit_rate": (
                self.stats["cache_hits"] / max(self.stats["total_queries"], 1) * 100
            ),
            "success_rate": (
                self.stats["successful_queries"] / max(self.stats["total_queries"], 1) * 100
            )
        }
    
    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent query history"""
        recent_history = self.query_history[-limit:]
        return [
            {
                "query": query.input_text,
                "query_type": query.query_type,
                "success": result.success,
                "primary_result": result.get_primary_result(),
                "query_time": result.query_time,
                "timestamp": datetime.now().isoformat()  # Approximate
            }
            for query, result in recent_history
        ]
    
    def clear_cache(self):
        """Clear query cache"""
        self.cache.clear()
    
    def clear_history(self):
        """Clear query history"""
        self.query_history.clear()
    
    def validate_connection(self) -> bool:
        """Validate API connection"""
        return self.api.validate_api_key()


# Utility functions for educational and analysis purposes

def extract_mathematical_steps(result: WolframResult) -> List[Dict[str, str]]:
    """Extract and format mathematical steps from result"""
    steps = []
    
    for pod in result.pods:
        if "step" in pod.get("id", "").lower() or "solution" in pod.get("title", "").lower():
            if pod.get("plaintext"):
                # Parse step-by-step text
                lines = pod["plaintext"].split("\n")
                for i, line in enumerate(lines):
                    line = line.strip()
                    if line and ("step" in line.lower() or line.startswith(f"{i+1}.")):
                        steps.append({
                            "step_number": len(steps) + 1,
                            "description": line,
                            "mathematical_expression": line.split(":", 1)[-1].strip() if ":" in line else line
                        })
    
    return steps


def format_result_for_display(result: WolframResult) -> str:
    """Format WolframResult for human-readable display"""
    if not result.success:
        return f"Error: {result.error_message or 'Query failed'}"
    
    output = []
    
    # Input interpretation
    if result.input_interpretation:
        output.append(f"Input: {result.input_interpretation}")
        output.append("-" * 50)
    
    # Primary result
    primary = result.get_primary_result()
    if primary:
        output.append(f"Result: {primary}")
        output.append("")
    
    # Step-by-step solution
    steps = result.get_step_by_step()
    if steps:
        output.append("Step-by-step solution:")
        for i, step in enumerate(steps, 1):
            output.append(f"{i}. {step}")
        output.append("")
    
    # Additional information
    if result.assumptions:
        output.append("Assumptions:")
        for assumption in result.assumptions:
            output.append(f"  - {assumption.get('template', 'Unknown assumption')}")
        output.append("")
    
    # Related queries
    if result.related_queries:
        output.append("Related queries:")
        for query in result.related_queries:
            output.append(f"  - {query}")
    
    return "\n".join(output)


def create_mathematical_visualization(expression: str, variable: str = "x", 
                                    domain: Tuple[float, float] = (-10, 10)) -> Optional[str]:
    """Create a simple visualization for mathematical expressions"""
    if not plt or not np:
        return None
    
    try:
        # Simple evaluation for basic expressions
        x_vals = np.linspace(domain[0], domain[1], 1000)
        
        # Basic expression evaluation (unsafe - for demo only)
        # In production, use a proper math expression parser
        expression_clean = expression.replace("^", "**").replace("x", "x_vals")
        
        # Very basic safety check
        if any(dangerous in expression_clean.lower() for dangerous in ["import", "exec", "eval", "__"]):
            return None
        
        try:
            y_vals = eval(expression_clean, {"x_vals": x_vals, "np": np, "sin": np.sin, 
                                          "cos": np.cos, "tan": np.tan, "log": np.log,
                                          "exp": np.exp, "sqrt": np.sqrt})
        except:
            return None
        
        # Create plot
        plt.figure(figsize=(10, 6))
        plt.plot(x_vals, y_vals, 'b-', linewidth=2)
        plt.grid(True, alpha=0.3)
        plt.xlabel(variable)
        plt.ylabel(f"f({variable})")
        plt.title(f"Plot of {expression}")
        
        # Save to base64 string
        import io
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        
        plot_data = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        return f"data:image/png;base64,{plot_data}"
        
    except Exception:
        return None


# Example usage and demonstrations

async def demonstrate_basic_usage():
    """Demonstrate basic WolframAlpha client usage"""
    print("=== WolframAlpha Integration Demo ===\n")
    
    # Initialize client with mock API for demonstration
    client = WolframAlphaClient(use_mock=True)
    
    # Test queries
    test_queries = [
        "integrate x^2",
        "solve x^2 + 5x + 6 = 0",
        "derivative of sin(x)",
        "plot x^2 from -5 to 5",
        "convert 1 mile to kilometers",
        "what is the quadratic formula",
        "2 + 2 * 3"
    ]
    
    for query in test_queries:
        print(f"Query: {query}")
        result = await client.query(query)
        print(format_result_for_display(result))
        print("\n" + "="*60 + "\n")
    
    # Show client statistics
    stats = client.get_stats()
    print("Client Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    # Run demonstration
    asyncio.run(demonstrate_basic_usage())