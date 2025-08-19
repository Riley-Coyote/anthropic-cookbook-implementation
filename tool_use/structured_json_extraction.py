#!/usr/bin/env python3
"""
Structured JSON Extraction using Claude and Tool Use
Based on the Anthropic Cookbook extracting_structured_json.ipynb example

This module provides production-ready tools for extracting structured JSON data
from various types of text using Claude's tool use feature.
"""

import os
import json
import logging
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, asdict
from enum import Enum
import re
from datetime import datetime
import requests
from bs4 import BeautifulSoup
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


class ExtractionType(Enum):
    """Types of extraction tasks supported"""
    ARTICLE_SUMMARY = "article_summary"
    NAMED_ENTITIES = "named_entities"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    TEXT_CLASSIFICATION = "text_classification"
    CUSTOM_SCHEMA = "custom_schema"
    KEY_VALUE_PAIRS = "key_value_pairs"


@dataclass
class ExtractionResult:
    """Data class for extraction results"""
    extraction_type: ExtractionType
    input_text: str
    extracted_data: Optional[Dict[str, Any]]
    error: Optional[str] = None
    timestamp: str = None
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "extraction_type": self.extraction_type.value,
            "input_text": self.input_text[:500] + "..." if len(self.input_text) > 500 else self.input_text,
            "extracted_data": self.extracted_data,
            "error": self.error,
            "timestamp": self.timestamp
        }


class StructuredJSONExtractor:
    """
    Main class for extracting structured JSON data from text using Claude
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-haiku-20240307"):
        """
        Initialize the JSON extractor
        
        Args:
            api_key: Anthropic API key (uses env var if not provided)
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.extraction_history: List[ExtractionResult] = []
    
    def extract_article_summary(
        self,
        article_text: str,
        include_counterpoint: bool = True
    ) -> ExtractionResult:
        """
        Extract a structured summary from an article
        
        Args:
            article_text: The article text to summarize
            include_counterpoint: Whether to include a counterpoint in the summary
            
        Returns:
            ExtractionResult with the structured summary
        """
        tool_schema = {
            "name": "print_summary",
            "description": "Prints a summary of the article.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "author": {"type": "string", "description": "Name of the article author"},
                    "topics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": 'Array of topics, e.g. ["tech", "politics"]. Should be as specific as possible.'
                    },
                    "summary": {"type": "string", "description": "Summary of the article. One or two paragraphs max."},
                    "coherence": {"type": "integer", "description": "Coherence of the article's key points, 0-100"},
                    "persuasion": {"type": "number", "description": "Article's persuasion score, 0.0-1.0"},
                    "key_points": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Main points of the article"
                    }
                },
                "required": ['author', 'topics', 'summary', 'coherence', 'persuasion', 'key_points']
            }
        }
        
        if include_counterpoint:
            tool_schema["input_schema"]["properties"]["counterpoint"] = {
                "type": "string",
                "description": "A potential counterargument to the article's main thesis"
            }
            tool_schema["input_schema"]["required"].append("counterpoint")
        
        query = f"""
<article>
{article_text}
</article>

Use the `print_summary` tool to extract a structured summary of this article.
"""
        
        return self._extract_with_tool(
            query=query,
            tool_schema=tool_schema,
            extraction_type=ExtractionType.ARTICLE_SUMMARY,
            input_text=article_text
        )
    
    def extract_named_entities(
        self,
        text: str,
        entity_types: Optional[List[str]] = None
    ) -> ExtractionResult:
        """
        Extract named entities from text
        
        Args:
            text: Text to extract entities from
            entity_types: Optional list of entity types to extract
            
        Returns:
            ExtractionResult with named entities
        """
        entity_types = entity_types or ["PERSON", "ORGANIZATION", "LOCATION", "DATE", "TIME", "MONEY", "PRODUCT"]
        
        tool_schema = {
            "name": "print_entities",
            "description": "Prints extracted named entities.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "entities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "The extracted entity name"},
                                "type": {
                                    "type": "string",
                                    "enum": entity_types,
                                    "description": f"The entity type (one of: {', '.join(entity_types)})"
                                },
                                "context": {"type": "string", "description": "The context in which the entity appears"},
                                "confidence": {"type": "number", "description": "Confidence score 0.0-1.0"}
                            },
                            "required": ["name", "type", "context", "confidence"]
                        }
                    }
                },
                "required": ["entities"]
            }
        }
        
        query = f"""
<document>
{text}
</document>

Use the print_entities tool to extract all named entities from this text.
Entity types to identify: {', '.join(entity_types)}
"""
        
        return self._extract_with_tool(
            query=query,
            tool_schema=tool_schema,
            extraction_type=ExtractionType.NAMED_ENTITIES,
            input_text=text
        )
    
    def analyze_sentiment(
        self,
        text: str,
        include_aspects: bool = False
    ) -> ExtractionResult:
        """
        Analyze sentiment of text
        
        Args:
            text: Text to analyze
            include_aspects: Whether to include aspect-based sentiment
            
        Returns:
            ExtractionResult with sentiment scores
        """
        tool_schema = {
            "name": "print_sentiment_scores",
            "description": "Prints the sentiment scores of a given text.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "overall_sentiment": {
                        "type": "string",
                        "enum": ["positive", "negative", "neutral", "mixed"],
                        "description": "Overall sentiment classification"
                    },
                    "positive_score": {"type": "number", "description": "Positive sentiment score, 0.0-1.0"},
                    "negative_score": {"type": "number", "description": "Negative sentiment score, 0.0-1.0"},
                    "neutral_score": {"type": "number", "description": "Neutral sentiment score, 0.0-1.0"},
                    "confidence": {"type": "number", "description": "Confidence in analysis, 0.0-1.0"},
                    "emotions": {
                        "type": "object",
                        "properties": {
                            "joy": {"type": "number"},
                            "anger": {"type": "number"},
                            "fear": {"type": "number"},
                            "sadness": {"type": "number"},
                            "surprise": {"type": "number"},
                            "disgust": {"type": "number"}
                        },
                        "description": "Detected emotion scores, 0.0-1.0"
                    }
                },
                "required": ["overall_sentiment", "positive_score", "negative_score", "neutral_score", "confidence"]
            }
        }
        
        if include_aspects:
            tool_schema["input_schema"]["properties"]["aspects"] = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "aspect": {"type": "string", "description": "The aspect being discussed"},
                        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                        "score": {"type": "number", "description": "Sentiment score for this aspect"}
                    },
                    "required": ["aspect", "sentiment", "score"]
                },
                "description": "Aspect-based sentiment analysis"
            }
        
        query = f"""
<text>
{text}
</text>

Use the print_sentiment_scores tool to analyze the sentiment of this text.
Provide detailed sentiment analysis including emotion detection.
"""
        
        if include_aspects:
            query += "\nAlso identify specific aspects mentioned and their associated sentiments."
        
        return self._extract_with_tool(
            query=query,
            tool_schema=tool_schema,
            extraction_type=ExtractionType.SENTIMENT_ANALYSIS,
            input_text=text
        )
    
    def classify_text(
        self,
        text: str,
        categories: List[str],
        multi_label: bool = True
    ) -> ExtractionResult:
        """
        Classify text into predefined categories
        
        Args:
            text: Text to classify
            categories: List of possible categories
            multi_label: Whether multiple categories can apply
            
        Returns:
            ExtractionResult with classification results
        """
        tool_schema = {
            "name": "print_classification",
            "description": "Prints the classification results.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "primary_category": {
                        "type": "string",
                        "enum": categories,
                        "description": "The primary category"
                    },
                    "categories": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "enum": categories,
                                    "description": "The category name"
                                },
                                "score": {"type": "number", "description": "Classification score, 0.0-1.0"},
                                "reasoning": {"type": "string", "description": "Brief reasoning for this score"}
                            },
                            "required": ["name", "score"]
                        }
                    },
                    "confidence": {"type": "number", "description": "Overall confidence in classification"}
                },
                "required": ["primary_category", "categories", "confidence"]
            }
        }
        
        query = f"""
<document>
{text}
</document>

Use the print_classification tool to classify this text.
Available categories: {', '.join(categories)}

{"This text can belong to multiple categories." if multi_label else "Choose only the single most appropriate category."}
Provide scores for all categories showing how well the text fits each one.
"""
        
        return self._extract_with_tool(
            query=query,
            tool_schema=tool_schema,
            extraction_type=ExtractionType.TEXT_CLASSIFICATION,
            input_text=text
        )
    
    def extract_custom_schema(
        self,
        text: str,
        schema: Dict[str, Any],
        instructions: str = ""
    ) -> ExtractionResult:
        """
        Extract data according to a custom schema
        
        Args:
            text: Text to extract from
            schema: Custom JSON schema for extraction
            instructions: Additional instructions for extraction
            
        Returns:
            ExtractionResult with custom extracted data
        """
        tool_schema = {
            "name": "extract_data",
            "description": "Extracts data according to the provided schema",
            "input_schema": schema
        }
        
        query = f"""
<document>
{text}
</document>

Use the extract_data tool to extract information according to the schema.
{instructions}
"""
        
        return self._extract_with_tool(
            query=query,
            tool_schema=tool_schema,
            extraction_type=ExtractionType.CUSTOM_SCHEMA,
            input_text=text
        )
    
    def extract_key_value_pairs(
        self,
        text: str,
        expected_keys: Optional[List[str]] = None
    ) -> ExtractionResult:
        """
        Extract arbitrary key-value pairs from text
        
        Args:
            text: Text to extract from
            expected_keys: Optional list of expected keys
            
        Returns:
            ExtractionResult with key-value pairs
        """
        tool_schema = {
            "name": "extract_characteristics",
            "description": "Extracts all characteristics/properties as key-value pairs",
            "input_schema": {
                "type": "object",
                "additionalProperties": True
            }
        }
        
        query = f"""
<text>
{text}
</text>

Use the extract_characteristics tool to extract all key characteristics, properties, or attributes mentioned in the text.
Extract them as key-value pairs where the key is the characteristic name and the value is its value.
"""
        
        if expected_keys:
            query += f"\nExpected keys might include: {', '.join(expected_keys)}"
        
        return self._extract_with_tool(
            query=query,
            tool_schema=tool_schema,
            extraction_type=ExtractionType.KEY_VALUE_PAIRS,
            input_text=text
        )
    
    def _extract_with_tool(
        self,
        query: str,
        tool_schema: Dict[str, Any],
        extraction_type: ExtractionType,
        input_text: str
    ) -> ExtractionResult:
        """
        Internal method to perform extraction using a tool
        
        Args:
            query: Query to send to Claude
            tool_schema: Tool schema definition
            extraction_type: Type of extraction
            input_text: Original input text
            
        Returns:
            ExtractionResult with extracted data or error
        """
        try:
            logger.info(f"Performing {extraction_type.value} extraction")
            
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                tools=[tool_schema],
                messages=[{"role": "user", "content": query}]
            )
            
            # Extract the tool use response
            extracted_data = None
            for content in response.content:
                if content.type == "tool_use" and content.name == tool_schema["name"]:
                    extracted_data = content.input
                    break
            
            if extracted_data:
                result = ExtractionResult(
                    extraction_type=extraction_type,
                    input_text=input_text,
                    extracted_data=extracted_data
                )
                logger.info(f"Extraction successful: {extraction_type.value}")
            else:
                result = ExtractionResult(
                    extraction_type=extraction_type,
                    input_text=input_text,
                    extracted_data=None,
                    error="No extraction found in response"
                )
                logger.warning(f"No extraction found for {extraction_type.value}")
            
            self.extraction_history.append(result)
            return result
            
        except Exception as e:
            error_msg = f"Extraction error: {str(e)}"
            logger.error(error_msg)
            result = ExtractionResult(
                extraction_type=extraction_type,
                input_text=input_text,
                extracted_data=None,
                error=error_msg
            )
            self.extraction_history.append(result)
            return result
    
    def extract_from_url(
        self,
        url: str,
        extraction_type: ExtractionType = ExtractionType.ARTICLE_SUMMARY,
        **kwargs
    ) -> ExtractionResult:
        """
        Extract structured data from a web page
        
        Args:
            url: URL to fetch and extract from
            extraction_type: Type of extraction to perform
            **kwargs: Additional arguments for the extraction method
            
        Returns:
            ExtractionResult with extracted data
        """
        try:
            logger.info(f"Fetching content from URL: {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Extract text content
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            # Perform extraction based on type
            if extraction_type == ExtractionType.ARTICLE_SUMMARY:
                return self.extract_article_summary(text, **kwargs)
            elif extraction_type == ExtractionType.NAMED_ENTITIES:
                return self.extract_named_entities(text, **kwargs)
            elif extraction_type == ExtractionType.SENTIMENT_ANALYSIS:
                return self.analyze_sentiment(text, **kwargs)
            elif extraction_type == ExtractionType.TEXT_CLASSIFICATION:
                return self.classify_text(text, **kwargs)
            else:
                return self.extract_key_value_pairs(text, **kwargs)
                
        except Exception as e:
            error_msg = f"Error fetching URL: {str(e)}"
            logger.error(error_msg)
            return ExtractionResult(
                extraction_type=extraction_type,
                input_text=url,
                extracted_data=None,
                error=error_msg
            )
    
    def batch_extract(
        self,
        texts: List[str],
        extraction_type: ExtractionType,
        **kwargs
    ) -> List[ExtractionResult]:
        """
        Perform batch extraction on multiple texts
        
        Args:
            texts: List of texts to extract from
            extraction_type: Type of extraction to perform
            **kwargs: Additional arguments for the extraction method
            
        Returns:
            List of ExtractionResult objects
        """
        results = []
        
        for i, text in enumerate(texts, 1):
            logger.info(f"Processing text {i}/{len(texts)}")
            
            if extraction_type == ExtractionType.ARTICLE_SUMMARY:
                result = self.extract_article_summary(text, **kwargs)
            elif extraction_type == ExtractionType.NAMED_ENTITIES:
                result = self.extract_named_entities(text, **kwargs)
            elif extraction_type == ExtractionType.SENTIMENT_ANALYSIS:
                result = self.analyze_sentiment(text, **kwargs)
            elif extraction_type == ExtractionType.TEXT_CLASSIFICATION:
                result = self.classify_text(text, **kwargs)
            else:
                result = self.extract_key_value_pairs(text, **kwargs)
            
            results.append(result)
        
        return results
    
    def get_history(self) -> List[ExtractionResult]:
        """Get extraction history"""
        return self.extraction_history
    
    def clear_history(self):
        """Clear extraction history"""
        self.extraction_history = []
    
    def save_results(self, filename: str, results: Optional[List[ExtractionResult]] = None):
        """
        Save extraction results to a JSON file
        
        Args:
            filename: Output filename
            results: Results to save (uses history if not provided)
        """
        results = results or self.extraction_history
        
        with open(filename, 'w') as f:
            json.dump(
                [r.to_dict() for r in results],
                f,
                indent=2,
                default=str
            )
        
        logger.info(f"Saved {len(results)} results to {filename}")


def main():
    """
    Main function demonstrating JSON extraction capabilities
    """
    # Initialize extractor
    extractor = StructuredJSONExtractor()
    
    print("\n" + "="*60)
    print("Structured JSON Extraction Demo")
    print("="*60)
    
    # Example 1: Named Entity Recognition
    print("\n1. Named Entity Recognition")
    print("-"*40)
    
    text = "John Smith works at Google in New York. He met with Sarah Johnson, the CEO of Acme Inc., last week in San Francisco."
    
    result = extractor.extract_named_entities(text)
    if result.extracted_data:
        print("Extracted Entities:")
        print(json.dumps(result.extracted_data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 2: Sentiment Analysis
    print("\n2. Sentiment Analysis")
    print("-"*40)
    
    text = "The product exceeded my expectations! The quality is outstanding and the customer service was incredibly helpful. However, the shipping took a bit longer than expected."
    
    result = extractor.analyze_sentiment(text, include_aspects=True)
    if result.extracted_data:
        print("Sentiment Analysis:")
        print(json.dumps(result.extracted_data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 3: Text Classification
    print("\n3. Text Classification")
    print("-"*40)
    
    text = "The new quantum computing breakthrough could revolutionize cryptography and pharmaceutical research."
    categories = ["Technology", "Science", "Business", "Health", "Politics", "Entertainment"]
    
    result = extractor.classify_text(text, categories)
    if result.extracted_data:
        print("Classification Results:")
        print(json.dumps(result.extracted_data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 4: Key-Value Extraction
    print("\n4. Key-Value Extraction")
    print("-"*40)
    
    text = "The laptop has 16GB RAM, 512GB SSD, Intel Core i7 processor, 15.6 inch display, and weighs 2.1kg. Battery life is approximately 10 hours."
    
    result = extractor.extract_key_value_pairs(text)
    if result.extracted_data:
        print("Extracted Properties:")
        print(json.dumps(result.extracted_data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Example 5: Custom Schema Extraction
    print("\n5. Custom Schema Extraction")
    print("-"*40)
    
    text = "The meeting is scheduled for March 15, 2024 at 2:30 PM in Conference Room B. Attendees include John, Sarah, and Mike. The agenda covers Q1 results and budget planning."
    
    custom_schema = {
        "type": "object",
        "properties": {
            "date": {"type": "string", "description": "Meeting date"},
            "time": {"type": "string", "description": "Meeting time"},
            "location": {"type": "string", "description": "Meeting location"},
            "attendees": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of attendees"
            },
            "agenda_items": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Agenda topics"
            }
        },
        "required": ["date", "time", "location", "attendees", "agenda_items"]
    }
    
    result = extractor.extract_custom_schema(
        text,
        custom_schema,
        "Extract meeting details from the text"
    )
    
    if result.extracted_data:
        print("Extracted Meeting Details:")
        print(json.dumps(result.extracted_data, indent=2))
    else:
        print(f"Error: {result.error}")
    
    # Save results
    print("\n" + "="*60)
    print("Saving Results")
    print("="*60)
    
    extractor.save_results("extraction_results.json")
    print(f"Total extractions performed: {len(extractor.get_history())}")


if __name__ == "__main__":
    main()