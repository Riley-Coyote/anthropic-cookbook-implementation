"""
Anthropic LLM Integration for LlamaIndex.

This module provides the core integration layer between LlamaIndex patterns
and Anthropic's Claude models, with support for both real and mock implementations.
"""

import os
import logging
import time
from typing import Any, Dict, List, Optional, Union, Callable
from dataclasses import dataclass

from .config import LlamaIndexConfig, ModelType
from .base_classes import QueryResult


@dataclass
class APIUsageStats:
    """Track API usage statistics."""
    
    total_requests: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    average_response_time: float = 0.0
    error_count: int = 0
    
    def add_request(self, tokens: int, response_time: float, cost: float = 0.0):
        """Add a request to the statistics."""
        self.total_requests += 1
        self.total_tokens += tokens
        self.total_cost += cost
        
        # Update running average
        self.average_response_time = (
            (self.average_response_time * (self.total_requests - 1) + response_time) 
            / self.total_requests
        )
    
    def add_error(self):
        """Add an error to the statistics."""
        self.error_count += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of usage statistics."""
        return {
            'total_requests': self.total_requests,
            'total_tokens': self.total_tokens,
            'total_cost': self.total_cost,
            'average_response_time': self.average_response_time,
            'error_count': self.error_count,
            'error_rate': self.error_count / max(1, self.total_requests)
        }


class AnthropicLLMIntegration:
    """
    Core integration class for using Anthropic Claude models with LlamaIndex.
    
    This class provides a unified interface for working with Claude models,
    whether using the actual Anthropic API or mock implementations for testing.
    """
    
    def __init__(self, config: LlamaIndexConfig):
        """
        Initialize the Anthropic integration.
        
        Args:
            config: Configuration object for the integration
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self._setup_logging()
        
        # Initialize components
        self.llm = None
        self.embed_model = None
        self.multimodal_llm = None
        
        # Usage tracking
        self.usage_stats = APIUsageStats()
        
        # Setup components
        self._setup_components()
    
    def _setup_logging(self):
        """Setup logging configuration."""
        if self.config.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    def _setup_components(self):
        """Setup LLM and embedding components based on configuration."""
        if self.config.use_mock:
            self._setup_mock_components()
        else:
            self._setup_real_components()
    
    def _setup_mock_components(self):
        """Setup mock components for testing."""
        from ..mock.mock_llm import MockAnthropicLLM
        from ..mock.mock_embeddings import MockEmbedding
        from ..mock.mock_multimodal import MockAnthropicMultiModal
        
        self.llm = MockAnthropicLLM(
            model=self.config.model_name,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        
        self.embed_model = MockEmbedding(
            model_name=self.config.embedding_model_name
        )
        
        self.multimodal_llm = MockAnthropicMultiModal(
            model=self.config.model_name,
            max_tokens=self.config.max_tokens or 1000
        )
        
        self.logger.info("Mock components initialized successfully")
    
    def _setup_real_components(self):
        """Setup real LlamaIndex components."""
        try:
            # Import real LlamaIndex components
            from llama_index.llms.anthropic import Anthropic
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            from llama_index.multi_modal_llms.anthropic import AnthropicMultiModal
            from llama_index.core import Settings
            
            # Setup LLM
            llm_kwargs = {
                'model': self.config.model_name,
                'temperature': self.config.temperature,
                'api_key': self.config.api_key
            }
            
            if self.config.max_tokens:
                llm_kwargs['max_tokens'] = self.config.max_tokens
            
            if self.config.timeout:
                llm_kwargs['timeout'] = self.config.timeout
            
            self.llm = Anthropic(**llm_kwargs)
            
            # Setup embedding model
            self.embed_model = HuggingFaceEmbedding(
                model_name=self.config.embedding_model_name
            )
            
            # Setup multimodal LLM
            multimodal_kwargs = {
                'model': self.config.model_name,
                'api_key': self.config.api_key
            }
            
            if self.config.max_tokens:
                multimodal_kwargs['max_tokens'] = self.config.max_tokens
            
            self.multimodal_llm = AnthropicMultiModal(**multimodal_kwargs)
            
            # Configure global settings
            Settings.llm = self.llm
            Settings.embed_model = self.embed_model
            Settings.chunk_size = self.config.chunk_size
            Settings.chunk_overlap = self.config.chunk_overlap
            
            self.logger.info("Real LlamaIndex components initialized successfully")
            
        except ImportError as e:
            raise ImportError(
                f"LlamaIndex components not available: {e}. "
                f"Install with: pip install llama-index llama-index-llms-anthropic "
                f"llama-index-embeddings-huggingface llama-index-multi-modal-llms-anthropic"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to setup real components: {e}")
    
    def complete(self, prompt: str, **kwargs) -> str:
        """
        Generate a completion using the configured LLM.
        
        Args:
            prompt: Input prompt
            **kwargs: Additional arguments for the LLM
            
        Returns:
            Generated response text
        """
        start_time = time.time()
        
        try:
            if hasattr(self.llm, 'complete'):
                response = self.llm.complete(prompt, **kwargs)
                response_text = str(response)
            else:
                # For mock implementations
                response_text = self.llm.generate(prompt, **kwargs)
            
            # Track usage
            response_time = time.time() - start_time
            self.usage_stats.add_request(
                tokens=len(response_text.split()),  # Rough token estimate
                response_time=response_time
            )
            
            return response_text
            
        except Exception as e:
            self.usage_stats.add_error()
            self.logger.error(f"Error in completion: {e}")
            raise
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embeddings for text.
        
        Args:
            text: Input text to embed
            
        Returns:
            List of embedding values
        """
        try:
            if hasattr(self.embed_model, 'get_text_embedding'):
                return self.embed_model.get_text_embedding(text)
            else:
                # For mock implementations
                return self.embed_model.embed(text)
                
        except Exception as e:
            self.logger.error(f"Error in text embedding: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            List of embedding lists
        """
        try:
            if hasattr(self.embed_model, 'get_text_embeddings'):
                return self.embed_model.get_text_embeddings(texts)
            else:
                # For mock implementations
                return [self.embed_text(text) for text in texts]
                
        except Exception as e:
            self.logger.error(f"Error in text embeddings: {e}")
            raise
    
    def process_multimodal(self, prompt: str, image_documents: List[Any], **kwargs) -> str:
        """
        Process multimodal input (text + images).
        
        Args:
            prompt: Text prompt
            image_documents: List of image documents
            **kwargs: Additional arguments
            
        Returns:
            Generated response text
        """
        start_time = time.time()
        
        try:
            if hasattr(self.multimodal_llm, 'complete'):
                response = self.multimodal_llm.complete(
                    prompt=prompt,
                    image_documents=image_documents,
                    **kwargs
                )
                response_text = str(response)
            else:
                # For mock implementations
                response_text = self.multimodal_llm.process(prompt, image_documents, **kwargs)
            
            # Track usage
            response_time = time.time() - start_time
            self.usage_stats.add_request(
                tokens=len(response_text.split()),
                response_time=response_time
            )
            
            return response_text
            
        except Exception as e:
            self.usage_stats.add_error()
            self.logger.error(f"Error in multimodal processing: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the configured models."""
        return {
            'llm_model': self.config.model_name,
            'embedding_model': self.config.embedding_model_name,
            'use_mock': self.config.use_mock,
            'temperature': self.config.temperature,
            'max_tokens': self.config.max_tokens,
            'chunk_size': self.config.chunk_size,
            'similarity_top_k': self.config.similarity_top_k
        }
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get API usage statistics."""
        return self.usage_stats.get_summary()
    
    def reset_usage_stats(self):
        """Reset usage statistics."""
        self.usage_stats = APIUsageStats()
    
    def validate_setup(self) -> Dict[str, Any]:
        """
        Validate that the integration is properly setup.
        
        Returns:
            Dictionary with validation results
        """
        results = {
            'llm_available': self.llm is not None,
            'embed_model_available': self.embed_model is not None,
            'multimodal_available': self.multimodal_llm is not None,
            'api_key_configured': bool(self.config.api_key) if not self.config.use_mock else True,
            'errors': []
        }
        
        # Test basic functionality
        try:
            if self.llm:
                test_response = self.complete("Hello, this is a test.")
                results['llm_test'] = len(test_response) > 0
            else:
                results['llm_test'] = False
                results['errors'].append("LLM not initialized")
        except Exception as e:
            results['llm_test'] = False
            results['errors'].append(f"LLM test failed: {e}")
        
        try:
            if self.embed_model:
                test_embedding = self.embed_text("test text")
                results['embedding_test'] = len(test_embedding) > 0
            else:
                results['embedding_test'] = False
                results['errors'].append("Embedding model not initialized")
        except Exception as e:
            results['embedding_test'] = False
            results['errors'].append(f"Embedding test failed: {e}")
        
        results['overall_status'] = (
            results['llm_available'] and 
            results['embed_model_available'] and 
            results['llm_test'] and 
            results['embedding_test']
        )
        
        return results
    
    def update_config(self, **kwargs):
        """Update configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                self.logger.warning(f"Unknown config parameter: {key}")
        
        # Re-setup components if necessary
        if any(key in kwargs for key in ['model_type', 'embedding_model', 'use_mock', 'api_key']):
            self.logger.info("Re-initializing components due to config change")
            self._setup_components()
    
    def get_cost_estimate(self, num_tokens: int, model_type: Optional[ModelType] = None) -> float:
        """
        Estimate the cost for a given number of tokens.
        
        Args:
            num_tokens: Number of tokens to estimate cost for
            model_type: Model type (uses config model if not specified)
            
        Returns:
            Estimated cost in USD
        """
        model = model_type or self.config.model_type
        
        # Pricing as of 2024 (per 1M tokens)
        pricing = {
            ModelType.CLAUDE_3_OPUS: {'input': 15.0, 'output': 75.0},
            ModelType.CLAUDE_3_SONNET: {'input': 3.0, 'output': 15.0},
            ModelType.CLAUDE_3_HAIKU: {'input': 0.25, 'output': 1.25},
            ModelType.CLAUDE_3_5_SONNET: {'input': 3.0, 'output': 15.0}
        }
        
        if model not in pricing:
            self.logger.warning(f"No pricing info for {model}, using Sonnet pricing")
            model = ModelType.CLAUDE_3_SONNET
        
        # Assume roughly 50/50 split between input and output tokens
        input_tokens = num_tokens * 0.6
        output_tokens = num_tokens * 0.4
        
        cost = (
            (input_tokens / 1_000_000) * pricing[model]['input'] +
            (output_tokens / 1_000_000) * pricing[model]['output']
        )
        
        return cost