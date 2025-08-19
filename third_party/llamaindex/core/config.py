"""
Configuration classes for LlamaIndex integrations.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from enum import Enum


class ModelType(Enum):
    """Supported Claude model types."""
    CLAUDE_3_OPUS = "claude-3-opus-20240229"
    CLAUDE_3_SONNET = "claude-3-sonnet-20240229"
    CLAUDE_3_HAIKU = "claude-3-haiku-20240307"
    CLAUDE_3_5_SONNET = "claude-3-5-sonnet-20241022"


class EmbeddingModel(Enum):
    """Supported embedding models."""
    BGE_BASE = "BAAI/bge-base-en-v1.5"
    BGE_LARGE = "BAAI/bge-large-en-v1.5"
    SENTENCE_TRANSFORMERS = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class LlamaIndexConfig:
    """Main configuration class for LlamaIndex integrations."""
    
    # Model configuration
    model_type: ModelType = ModelType.CLAUDE_3_OPUS
    embedding_model: EmbeddingModel = EmbeddingModel.BGE_BASE
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    
    # RAG configuration
    chunk_size: int = 512
    chunk_overlap: int = 50
    similarity_top_k: int = 3
    
    # API configuration
    api_key: Optional[str] = field(default_factory=lambda: os.getenv('ANTHROPIC_API_KEY'))
    api_base: Optional[str] = None
    
    # Runtime configuration
    use_mock: bool = False
    verbose: bool = True
    timeout: float = 30.0
    
    # Evaluation configuration
    evaluation_enabled: bool = True
    evaluation_metrics: List[str] = field(default_factory=lambda: ["relevance", "faithfulness", "context_precision"])
    
    # Advanced configuration
    custom_settings: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if not self.use_mock and not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable must be set when use_mock=False. "
                "Set use_mock=True for testing without API access."
            )
    
    @property
    def model_name(self) -> str:
        """Get the model name string."""
        return self.model_type.value
    
    @property
    def embedding_model_name(self) -> str:
        """Get the embedding model name string."""
        return self.embedding_model.value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'model_type': self.model_type.value,
            'embedding_model': self.embedding_model.value,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'similarity_top_k': self.similarity_top_k,
            'use_mock': self.use_mock,
            'verbose': self.verbose,
            'timeout': self.timeout,
            'evaluation_enabled': self.evaluation_enabled,
            'evaluation_metrics': self.evaluation_metrics,
            'custom_settings': self.custom_settings
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LlamaIndexConfig':
        """Create config from dictionary."""
        # Convert string model types back to enums
        if 'model_type' in data and isinstance(data['model_type'], str):
            data['model_type'] = ModelType(data['model_type'])
        
        if 'embedding_model' in data and isinstance(data['embedding_model'], str):
            data['embedding_model'] = EmbeddingModel(data['embedding_model'])
        
        return cls(**data)
    
    def copy(self, **kwargs) -> 'LlamaIndexConfig':
        """Create a copy of the config with optional overrides."""
        data = self.to_dict()
        data.update(kwargs)
        return self.from_dict(data)


@dataclass
class RAGConfig(LlamaIndexConfig):
    """Specialized configuration for RAG systems."""
    
    # RAG-specific settings
    response_mode: str = "compact"
    streaming: bool = False
    include_metadata: bool = True
    
    # Vector store configuration
    vector_store_type: str = "simple"
    vector_store_config: Dict[str, Any] = field(default_factory=dict)
    
    # Document processing
    text_splitter_type: str = "sentence"
    text_splitter_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentConfig(LlamaIndexConfig):
    """Specialized configuration for agent systems."""
    
    # Agent-specific settings
    max_iterations: int = 10
    tool_timeout: float = 30.0
    enable_memory: bool = True
    memory_type: str = "simple"
    
    # ReAct configuration
    react_prompt_template: Optional[str] = None
    tool_selection_strategy: str = "auto"


@dataclass
class MultiModalConfig(LlamaIndexConfig):
    """Specialized configuration for multi-modal systems."""
    
    # Multi-modal specific settings
    image_detail: str = "auto"  # auto, low, high
    max_image_size: int = 20 * 1024 * 1024  # 20MB
    supported_formats: List[str] = field(default_factory=lambda: ["png", "jpg", "jpeg", "webp", "gif"])
    
    # Vision model configuration
    vision_model: str = "claude-3-opus-20240229"  # All Claude 3 models support vision


@dataclass
class EvaluationConfig:
    """Configuration for evaluation frameworks."""
    
    # Evaluation settings
    metrics: List[str] = field(default_factory=lambda: ["relevance", "faithfulness", "context_precision"])
    batch_size: int = 10
    num_workers: int = 1
    
    # Output configuration
    output_dir: str = "./evaluation_results"
    save_intermediate: bool = True
    
    # Evaluation model configuration
    eval_model: ModelType = ModelType.CLAUDE_3_SONNET  # Use cheaper model for evaluation
    eval_temperature: float = 0.0


def get_default_config(config_type: str = "basic") -> LlamaIndexConfig:
    """Get default configuration for different use cases."""
    
    configs = {
        "basic": LlamaIndexConfig(),
        "rag": RAGConfig(),
        "agent": AgentConfig(),
        "multimodal": MultiModalConfig(),
        "production": LlamaIndexConfig(
            model_type=ModelType.CLAUDE_3_SONNET,  # Cheaper for production
            temperature=0.0,
            chunk_size=1024,
            similarity_top_k=5,
            verbose=False,
            evaluation_enabled=True
        ),
        "development": LlamaIndexConfig(
            use_mock=True,
            verbose=True,
            evaluation_enabled=False
        )
    }
    
    return configs.get(config_type, LlamaIndexConfig())