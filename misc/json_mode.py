#!/usr/bin/env python3
"""
JSON Mode Implementation for Claude
Based on the Anthropic Cookbook how_to_enable_json_mode.ipynb example

This module provides reliable JSON extraction from Claude responses
without a formal JSON mode, using various techniques.
"""

import os
import json
import re
import logging
from typing import Dict, Any, Optional, List, Union, Type
from dataclasses import dataclass, asdict
from enum import Enum
from pydantic import BaseModel, ValidationError
from anthropic import Anthropic
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class JSONExtractionMethod(Enum):
    """Methods for extracting JSON from Claude responses"""
    BASIC = "basic"  # Simple string search
    PREFILLED = "prefilled"  # Prefill assistant response with "{"
    XML_TAGS = "xml_tags"  # Use XML tags for complex outputs
    CODE_BLOCK = "code_block"  # Extract from markdown code blocks
    SMART = "smart"  # Automatically choose best method


@dataclass
class JSONExtractionResult:
    """Result of JSON extraction attempt"""
    success: bool
    data: Optional[Union[Dict, List]] = None
    raw_response: Optional[str] = None
    error: Optional[str] = None
    method_used: Optional[JSONExtractionMethod] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)


class JSONExtractor:
    """Utility class for extracting JSON from text"""
    
    @staticmethod
    def extract_basic(text: str) -> Optional[Union[Dict, List]]:
        """
        Basic JSON extraction using string search
        
        Args:
            text: Text containing JSON
            
        Returns:
            Extracted JSON object or None
        """
        try:
            # Find first { or [
            json_start = -1
            json_end = -1
            
            # Check for object
            if "{" in text:
                json_start = text.index("{")
                json_end = text.rfind("}") + 1
            # Check for array
            elif "[" in text:
                json_start = text.index("[")
                json_end = text.rfind("]") + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = text[json_start:json_end]
                return json.loads(json_str)
            
            return None
            
        except (ValueError, json.JSONDecodeError) as e:
            logger.debug(f"Basic extraction failed: {e}")
            return None
    
    @staticmethod
    def extract_from_code_block(text: str) -> Optional[Union[Dict, List]]:
        """
        Extract JSON from markdown code blocks
        
        Args:
            text: Text containing code blocks
            
        Returns:
            Extracted JSON object or None
        """
        try:
            # Pattern for ```json ... ``` or ``` ... ```
            patterns = [
                r'```json\s*([\s\S]*?)```',
                r'```\s*([\s\S]*?)```'
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    try:
                        return json.loads(match.strip())
                    except json.JSONDecodeError:
                        continue
            
            return None
            
        except Exception as e:
            logger.debug(f"Code block extraction failed: {e}")
            return None
    
    @staticmethod
    def extract_from_xml_tags(text: str, tag: str) -> List[Union[Dict, List]]:
        """
        Extract JSON from XML tags
        
        Args:
            text: Text containing XML tags
            tag: Tag name to search for
            
        Returns:
            List of extracted JSON objects
        """
        try:
            pattern = f"<{tag}>(.+?)</{tag}>"
            matches = re.findall(pattern, text, re.DOTALL)
            
            results = []
            for match in matches:
                try:
                    json_obj = json.loads(match.strip())
                    results.append(json_obj)
                except json.JSONDecodeError:
                    continue
            
            return results
            
        except Exception as e:
            logger.debug(f"XML tag extraction failed: {e}")
            return []
    
    @staticmethod
    def extract_smart(text: str) -> Optional[Union[Dict, List]]:
        """
        Smart extraction that tries multiple methods
        
        Args:
            text: Text containing JSON
            
        Returns:
            Extracted JSON object or None
        """
        # Try code block first (most reliable if present)
        result = JSONExtractor.extract_from_code_block(text)
        if result is not None:
            return result
        
        # Try basic extraction
        result = JSONExtractor.extract_basic(text)
        if result is not None:
            return result
        
        # Try looking for common JSON tags
        for tag in ["json", "data", "result", "output"]:
            results = JSONExtractor.extract_from_xml_tags(text, tag)
            if results:
                return results[0]
        
        return None


class ClaudeJSONMode:
    """
    Main class for getting reliable JSON output from Claude
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "claude-3-haiku-20240307",
        default_method: JSONExtractionMethod = JSONExtractionMethod.SMART
    ):
        """
        Initialize Claude JSON Mode
        
        Args:
            api_key: Anthropic API key
            model_name: Claude model to use
            default_method: Default extraction method
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.default_method = default_method
        self.extractor = JSONExtractor()
    
    def get_json(
        self,
        prompt: str,
        method: Optional[JSONExtractionMethod] = None,
        schema: Optional[Type[BaseModel]] = None,
        examples: Optional[List[Dict]] = None,
        max_tokens: int = 1024
    ) -> JSONExtractionResult:
        """
        Get JSON response from Claude
        
        Args:
            prompt: User prompt
            method: Extraction method to use
            schema: Optional Pydantic model for validation
            examples: Optional examples to include
            max_tokens: Maximum tokens in response
            
        Returns:
            JSONExtractionResult with extracted data
        """
        method = method or self.default_method
        
        try:
            if method == JSONExtractionMethod.BASIC:
                return self._get_json_basic(prompt, schema, examples, max_tokens)
            elif method == JSONExtractionMethod.PREFILLED:
                return self._get_json_prefilled(prompt, schema, examples, max_tokens)
            elif method == JSONExtractionMethod.XML_TAGS:
                return self._get_json_xml(prompt, schema, examples, max_tokens)
            elif method == JSONExtractionMethod.CODE_BLOCK:
                return self._get_json_code_block(prompt, schema, examples, max_tokens)
            else:  # SMART
                return self._get_json_smart(prompt, schema, examples, max_tokens)
                
        except Exception as e:
            logger.error(f"JSON extraction error: {e}")
            return JSONExtractionResult(
                success=False,
                error=str(e),
                method_used=method
            )
    
    def _get_json_basic(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]],
        examples: Optional[List[Dict]],
        max_tokens: int
    ) -> JSONExtractionResult:
        """Get JSON using basic extraction"""
        # Build prompt
        full_prompt = self._build_prompt(prompt, schema, examples, method="basic")
        
        # Get response
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": full_prompt}]
        )
        
        raw_response = response.content[0].text
        
        # Extract JSON
        data = self.extractor.extract_basic(raw_response)
        
        if data is not None:
            # Validate if schema provided
            if schema:
                try:
                    validated = schema(**data) if isinstance(data, dict) else schema(data)
                    data = validated.model_dump()
                except ValidationError as e:
                    return JSONExtractionResult(
                        success=False,
                        raw_response=raw_response,
                        error=f"Validation error: {e}",
                        method_used=JSONExtractionMethod.BASIC
                    )
            
            return JSONExtractionResult(
                success=True,
                data=data,
                raw_response=raw_response,
                method_used=JSONExtractionMethod.BASIC
            )
        
        return JSONExtractionResult(
            success=False,
            raw_response=raw_response,
            error="No valid JSON found",
            method_used=JSONExtractionMethod.BASIC
        )
    
    def _get_json_prefilled(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]],
        examples: Optional[List[Dict]],
        max_tokens: int
    ) -> JSONExtractionResult:
        """Get JSON using prefilled assistant response"""
        # Build prompt
        full_prompt = self._build_prompt(prompt, schema, examples, method="prefilled")
        
        # Get response with prefilled start
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[
                {"role": "user", "content": full_prompt},
                {"role": "assistant", "content": "{"}
            ]
        )
        
        raw_response = "{" + response.content[0].text
        
        # Extract JSON
        data = self.extractor.extract_basic(raw_response)
        
        if data is not None:
            # Validate if schema provided
            if schema:
                try:
                    validated = schema(**data) if isinstance(data, dict) else schema(data)
                    data = validated.model_dump()
                except ValidationError as e:
                    return JSONExtractionResult(
                        success=False,
                        raw_response=raw_response,
                        error=f"Validation error: {e}",
                        method_used=JSONExtractionMethod.PREFILLED
                    )
            
            return JSONExtractionResult(
                success=True,
                data=data,
                raw_response=raw_response,
                method_used=JSONExtractionMethod.PREFILLED
            )
        
        return JSONExtractionResult(
            success=False,
            raw_response=raw_response,
            error="No valid JSON found",
            method_used=JSONExtractionMethod.PREFILLED
        )
    
    def _get_json_xml(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]],
        examples: Optional[List[Dict]],
        max_tokens: int
    ) -> JSONExtractionResult:
        """Get JSON using XML tags"""
        # Build prompt with XML instructions
        full_prompt = self._build_prompt(prompt, schema, examples, method="xml")
        full_prompt += "\n\nPlease output your JSON response within <json></json> tags."
        
        # Get response
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": full_prompt}]
        )
        
        raw_response = response.content[0].text
        
        # Extract JSON from tags
        results = self.extractor.extract_from_xml_tags(raw_response, "json")
        
        if results:
            data = results[0]
            
            # Validate if schema provided
            if schema:
                try:
                    validated = schema(**data) if isinstance(data, dict) else schema(data)
                    data = validated.model_dump()
                except ValidationError as e:
                    return JSONExtractionResult(
                        success=False,
                        raw_response=raw_response,
                        error=f"Validation error: {e}",
                        method_used=JSONExtractionMethod.XML_TAGS
                    )
            
            return JSONExtractionResult(
                success=True,
                data=data,
                raw_response=raw_response,
                method_used=JSONExtractionMethod.XML_TAGS
            )
        
        return JSONExtractionResult(
            success=False,
            raw_response=raw_response,
            error="No JSON found in XML tags",
            method_used=JSONExtractionMethod.XML_TAGS
        )
    
    def _get_json_code_block(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]],
        examples: Optional[List[Dict]],
        max_tokens: int
    ) -> JSONExtractionResult:
        """Get JSON using code blocks"""
        # Build prompt with code block instructions
        full_prompt = self._build_prompt(prompt, schema, examples, method="code_block")
        full_prompt += "\n\nPlease output your JSON response in a markdown code block with ```json```."
        
        # Get response
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": full_prompt}]
        )
        
        raw_response = response.content[0].text
        
        # Extract JSON from code block
        data = self.extractor.extract_from_code_block(raw_response)
        
        if data is not None:
            # Validate if schema provided
            if schema:
                try:
                    validated = schema(**data) if isinstance(data, dict) else schema(data)
                    data = validated.model_dump()
                except ValidationError as e:
                    return JSONExtractionResult(
                        success=False,
                        raw_response=raw_response,
                        error=f"Validation error: {e}",
                        method_used=JSONExtractionMethod.CODE_BLOCK
                    )
            
            return JSONExtractionResult(
                success=True,
                data=data,
                raw_response=raw_response,
                method_used=JSONExtractionMethod.CODE_BLOCK
            )
        
        return JSONExtractionResult(
            success=False,
            raw_response=raw_response,
            error="No JSON found in code blocks",
            method_used=JSONExtractionMethod.CODE_BLOCK
        )
    
    def _get_json_smart(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]],
        examples: Optional[List[Dict]],
        max_tokens: int
    ) -> JSONExtractionResult:
        """Get JSON using smart extraction"""
        # Build prompt
        full_prompt = self._build_prompt(prompt, schema, examples, method="smart")
        full_prompt += "\n\nPlease output valid JSON."
        
        # Get response
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": full_prompt}]
        )
        
        raw_response = response.content[0].text
        
        # Try smart extraction
        data = self.extractor.extract_smart(raw_response)
        
        if data is not None:
            # Validate if schema provided
            if schema:
                try:
                    validated = schema(**data) if isinstance(data, dict) else schema(data)
                    data = validated.model_dump()
                except ValidationError as e:
                    return JSONExtractionResult(
                        success=False,
                        raw_response=raw_response,
                        error=f"Validation error: {e}",
                        method_used=JSONExtractionMethod.SMART
                    )
            
            return JSONExtractionResult(
                success=True,
                data=data,
                raw_response=raw_response,
                method_used=JSONExtractionMethod.SMART
            )
        
        return JSONExtractionResult(
            success=False,
            raw_response=raw_response,
            error="No valid JSON found with smart extraction",
            method_used=JSONExtractionMethod.SMART
        )
    
    def _build_prompt(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]],
        examples: Optional[List[Dict]],
        method: str
    ) -> str:
        """
        Build complete prompt with schema and examples
        
        Args:
            prompt: Base prompt
            schema: Optional Pydantic schema
            examples: Optional examples
            method: Extraction method being used
            
        Returns:
            Complete prompt string
        """
        parts = [prompt]
        
        # Add schema if provided
        if schema:
            schema_json = schema.model_json_schema()
            parts.append(f"\nExpected JSON schema:\n```json\n{json.dumps(schema_json, indent=2)}\n```")
        
        # Add examples if provided
        if examples:
            parts.append("\nExamples:")
            for i, example in enumerate(examples, 1):
                parts.append(f"\nExample {i}:\n```json\n{json.dumps(example, indent=2)}\n```")
        
        return "\n".join(parts)
    
    def batch_get_json(
        self,
        prompts: List[str],
        method: Optional[JSONExtractionMethod] = None,
        schema: Optional[Type[BaseModel]] = None
    ) -> List[JSONExtractionResult]:
        """
        Get JSON responses for multiple prompts
        
        Args:
            prompts: List of prompts
            method: Extraction method to use
            schema: Optional Pydantic model for validation
            
        Returns:
            List of JSONExtractionResult objects
        """
        results = []
        
        for prompt in prompts:
            result = self.get_json(prompt, method=method, schema=schema)
            results.append(result)
        
        return results


# Example Pydantic models for validation
class Athlete(BaseModel):
    """Model for athlete data"""
    name: str
    sport: str
    country: Optional[str] = None
    medals: Optional[int] = None


class AthleteList(BaseModel):
    """Model for list of athletes"""
    athletes: List[Athlete]


class Product(BaseModel):
    """Model for product data"""
    name: str
    price: float
    category: str
    in_stock: bool
    description: Optional[str] = None


def main():
    """
    Main function demonstrating JSON mode capabilities
    """
    # Initialize JSON mode
    json_mode = ClaudeJSONMode()
    
    print("\n" + "="*60)
    print("Claude JSON Mode Demo")
    print("="*60)
    
    # Example 1: Basic JSON extraction
    print("\n1. Basic JSON Extraction")
    print("-"*40)
    
    result = json_mode.get_json(
        "Give me a JSON object with 3 famous scientists and their key discoveries",
        method=JSONExtractionMethod.BASIC
    )
    
    if result.success:
        print("Extracted JSON:")
        print(json.dumps(result.data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 2: Prefilled method
    print("\n2. Prefilled Method")
    print("-"*40)
    
    result = json_mode.get_json(
        "Create a JSON array of 5 programming languages with their creation years",
        method=JSONExtractionMethod.PREFILLED
    )
    
    if result.success:
        print("Extracted JSON:")
        print(json.dumps(result.data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 3: XML tags method
    print("\n3. XML Tags Method")
    print("-"*40)
    
    result = json_mode.get_json(
        "Generate a JSON object with weather data for a city",
        method=JSONExtractionMethod.XML_TAGS
    )
    
    if result.success:
        print("Extracted JSON:")
        print(json.dumps(result.data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 4: With Pydantic validation
    print("\n4. With Pydantic Validation")
    print("-"*40)
    
    result = json_mode.get_json(
        "Give me JSON data for 3 Olympic athletes",
        schema=AthleteList,
        method=JSONExtractionMethod.SMART
    )
    
    if result.success:
        print("Validated JSON:")
        print(json.dumps(result.data, indent=2))
        print(f"Method used: {result.method_used.value}")
    else:
        print(f"Error: {result.error}")
    
    # Example 5: With examples
    print("\n5. With Examples")
    print("-"*40)
    
    examples = [
        {
            "name": "iPhone 14",
            "price": 999.99,
            "category": "Electronics",
            "in_stock": True,
            "description": "Latest Apple smartphone"
        }
    ]
    
    result = json_mode.get_json(
        "Generate JSON for a laptop product",
        schema=Product,
        examples=examples,
        method=JSONExtractionMethod.SMART
    )
    
    if result.success:
        print("Generated Product JSON:")
        print(json.dumps(result.data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 6: Batch processing
    print("\n6. Batch Processing")
    print("-"*40)
    
    prompts = [
        "JSON with 2 colors and their hex codes",
        "JSON with days of the week",
        "JSON with 3 mathematical constants"
    ]
    
    results = json_mode.batch_get_json(prompts)
    
    for i, result in enumerate(results, 1):
        if result.success:
            print(f"Result {i}: {json.dumps(result.data)[:100]}...")
        else:
            print(f"Result {i}: Error - {result.error}")


if __name__ == "__main__":
    main()