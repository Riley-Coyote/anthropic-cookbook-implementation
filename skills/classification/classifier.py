"""
Classification implementations for insurance support tickets.

This module provides various classification strategies using Claude,
from simple prompting to RAG-enhanced classification with Chain of Thought.
"""

import textwrap
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import anthropic
import os

from .vector_db import VectorDB

logger = logging.getLogger(__name__)


class BaseClassifier(ABC):
    """Base class for all classifiers."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307"):
        """
        Initialize classifier.
        
        Args:
            api_key: Anthropic API key. If None, will use ANTHROPIC_API_KEY env var.
            model: Claude model to use.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
            
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
    
    @abstractmethod
    def classify(self, text: str) -> str:
        """Classify a text input and return the predicted category."""
        pass


class InsuranceTicketClassifier:
    """Main classifier interface for insurance support tickets."""
    
    # Category definitions in XML format
    CATEGORIES_XML = textwrap.dedent("""<category> 
        <label>Billing Inquiries</label>
        <content> Questions about invoices, charges, fees, and premiums Requests for clarification on billing statements Inquiries about payment methods and due dates 
        </content> 
    </category> 
    <category> 
        <label>Policy Administration</label>
        <content> Requests for policy changes, updates, or cancellations Questions about policy renewals and reinstatements Inquiries about adding or removing coverage options 
        </content> 
    </category> 
    <category> 
        <label>Claims Assistance</label> 
        <content> Questions about the claims process and filing procedures Requests for help with submitting claim documentation Inquiries about claim status and payout timelines 
        </content> 
    </category> 
    <category> 
        <label>Coverage Explanations</label> 
        <content> Questions about what is covered under specific policy types Requests for clarification on coverage limits and exclusions Inquiries about deductibles and out-of-pocket expenses 
        </content> 
    </category> 
    <category> 
        <label>Quotes and Proposals</label> 
        <content> Requests for new policy quotes and price comparisons Questions about available discounts and bundling options Inquiries about switching from another insurer 
        </content> 
    </category> 
    <category> 
        <label>Account Management</label> 
        <content> Requests for login credentials or password resets Questions about online account features and functionality Inquiries about updating contact or personal information 
        </content> 
    </category> 
    <category> 
        <label>Billing Disputes</label> 
        <content> Complaints about unexpected or incorrect charges Requests for refunds or premium adjustments Inquiries about late fees or collection notices 
        </content> 
    </category> 
    <category> 
        <label>Claims Disputes</label> 
        <content> Complaints about denied or underpaid claims Requests for reconsideration of claim decisions Inquiries about appealing a claim outcome 
        </content> 
    </category> 
    <category> 
        <label>Policy Comparisons</label> 
        <content> Questions about the differences between policy options Requests for help deciding between coverage levels Inquiries about how policies compare to competitors' offerings 
        </content> 
    </category> 
    <category> 
        <label>General Inquiries</label> 
        <content> Questions about company contact information or hours of operation Requests for general information about products or services Inquiries that don't fit neatly into other categories 
        </content> 
    </category>""")
    
    # List of valid category labels
    CATEGORY_LABELS = [
        "Billing Inquiries",
        "Policy Administration", 
        "Claims Assistance",
        "Coverage Explanations",
        "Quotes and Proposals",
        "Account Management",
        "Billing Disputes",
        "Claims Disputes", 
        "Policy Comparisons",
        "General Inquiries"
    ]


class SimpleClassifier(BaseClassifier, InsuranceTicketClassifier):
    """Simple classification using basic prompting."""
    
    def classify(self, text: str) -> str:
        """
        Classify text using simple prompting.
        
        Args:
            text: Input text to classify.
            
        Returns:
            Predicted category label.
        """
        prompt = textwrap.dedent("""
        You will classify a customer support ticket into one of the following categories:
        <categories>
            {{categories}}
        </categories>

        Here is the customer support ticket:
        <ticket>
            {{ticket}}
        </ticket>

        Respond with just the label of the category between category tags.
        """).replace("{{categories}}", self.CATEGORIES_XML).replace("{{ticket}}", text)
        
        try:
            response = self.client.messages.create(
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<category>"}
                ],
                stop_sequences=["</category>"],
                max_tokens=4096,
                temperature=0.0,
                model=self.model
            )
            
            result = response.content[0].text.strip()
            
            # Validate result is a known category
            if result not in self.CATEGORY_LABELS:
                logger.warning(f"Unknown category returned: {result}")
                return "General Inquiries"  # Default fallback
                
            return result
            
        except Exception as e:
            logger.error(f"Error in classification: {e}")
            return "General Inquiries"  # Default fallback


class RAGClassifier(BaseClassifier, InsuranceTicketClassifier):
    """RAG-enhanced classification using similar examples."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307",
                 vector_db: Optional[VectorDB] = None):
        """
        Initialize RAG classifier.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            vector_db: Pre-initialized vector database. If None, creates new one.
        """
        super().__init__(api_key, model)
        self.vector_db = vector_db or VectorDB()
    
    def load_training_data(self, training_data: List[Dict[str, Any]]) -> None:
        """Load training data into vector database."""
        self.vector_db.load_data(training_data)
    
    def classify(self, text: str) -> str:
        """
        Classify text using RAG with similar examples.
        
        Args:
            text: Input text to classify.
            
        Returns:
            Predicted category label.
        """
        # Get similar examples
        similar_examples = self.vector_db.search(text, k=5)
        
        # Build examples string
        examples_string = ""
        for example in similar_examples:
            examples_string += textwrap.dedent(f"""
            <example>
                <query>
                    "{example["metadata"]["text"]}"
                </query>
                <label>
                    {example["metadata"]["label"]}
                </label>
            </example>
            """)
        
        prompt = textwrap.dedent("""
        You will classify a customer support ticket into one of the following categories:
        <categories>
            {{categories}}
        </categories>

        Here is the customer support ticket:
        <ticket>
            {{ticket}}
        </ticket>

        Use the following examples to help you classify the query:
        <examples>
            {{examples}}
        </examples>

        Respond with just the label of the category between category tags.
        """).replace("{{categories}}", self.CATEGORIES_XML).replace("{{ticket}}", text).replace("{{examples}}", examples_string)
        
        try:
            response = self.client.messages.create(
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<category>"}
                ],
                stop_sequences=["</category>"],
                max_tokens=4096,
                temperature=0.0,
                model=self.model
            )
            
            result = response.content[0].text.strip()
            
            # Validate result is a known category
            if result not in self.CATEGORY_LABELS:
                logger.warning(f"Unknown category returned: {result}")
                return "General Inquiries"
                
            return result
            
        except Exception as e:
            logger.error(f"Error in RAG classification: {e}")
            return "General Inquiries"


class RAGChainOfThoughtClassifier(BaseClassifier, InsuranceTicketClassifier):
    """RAG-enhanced classification with Chain of Thought reasoning."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307",
                 vector_db: Optional[VectorDB] = None):
        """
        Initialize RAG Chain of Thought classifier.
        
        Args:
            api_key: Anthropic API key.
            model: Claude model to use.
            vector_db: Pre-initialized vector database. If None, creates new one.
        """
        super().__init__(api_key, model)
        self.vector_db = vector_db or VectorDB()
    
    def load_training_data(self, training_data: List[Dict[str, Any]]) -> None:
        """Load training data into vector database."""
        self.vector_db.load_data(training_data)
    
    def classify(self, text: str) -> str:
        """
        Classify text using RAG with Chain of Thought reasoning.
        
        Args:
            text: Input text to classify.
            
        Returns:
            Predicted category label.
        """
        # Get similar examples
        similar_examples = self.vector_db.search(text, k=5)
        
        # Build examples string
        examples_string = ""
        for example in similar_examples:
            examples_string += textwrap.dedent(f"""
            <example>
                <query>
                    "{example["metadata"]["text"]}"
                </query>
                <label>
                    {example["metadata"]["label"]}
                </label>
            </example>
            """)
        
        prompt = textwrap.dedent("""
        You will classify a customer support ticket into one of the following categories:
        <categories>
            {{categories}}
        </categories>

        Here is the customer support ticket:
        <ticket>
            {{ticket}}
        </ticket>

        Use the following examples to help you classify the query:
        <examples>
            {{examples}}
        </examples>

        First you will think step-by-step about the problem in scratchpad tags.
        You should consider all the information provided and create a concrete argument for your classification.
        
        Respond using this format:
        <response>
            <scratchpad>Your thoughts and analysis go here</scratchpad>
            <category>The category label you chose goes here</category>
        </response>
        """).replace("{{categories}}", self.CATEGORIES_XML).replace("{{ticket}}", text).replace("{{examples}}", examples_string)
        
        try:
            response = self.client.messages.create(
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<response><scratchpad>"}
                ],
                stop_sequences=["</category>"],
                max_tokens=4096,
                temperature=0.0,
                model=self.model
            )
            
            # Extract category from response
            content = response.content[0].text
            if "<category>" in content:
                result = content.split("<category>")[1].strip()
            else:
                # Fallback parsing
                result = content.split("</scratchpad>")[-1].strip()
                if result.startswith("<category>"):
                    result = result[len("<category>"):].strip()
            
            # Validate result is a known category
            if result not in self.CATEGORY_LABELS:
                logger.warning(f"Unknown category returned: {result}")
                return "General Inquiries"
                
            return result
            
        except Exception as e:
            logger.error(f"Error in RAG Chain of Thought classification: {e}")
            return "General Inquiries"