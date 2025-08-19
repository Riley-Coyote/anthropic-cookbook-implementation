"""
Utility functions for LlamaIndex integrations.
"""

import os
import logging
import sys
import json
import time
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import hashlib


def setup_logging(level: str = "INFO", format_string: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration for LlamaIndex integrations.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string for log messages
        
    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger('llamaindex_anthropic')
    return logger


def validate_api_key(api_key: Optional[str] = None) -> bool:
    """
    Validate that an Anthropic API key is available and properly formatted.
    
    Args:
        api_key: API key to validate (uses environment variable if not provided)
        
    Returns:
        True if API key is valid, False otherwise
    """
    key = api_key or os.getenv('ANTHROPIC_API_KEY')
    
    if not key:
        return False
    
    # Basic format validation for Anthropic API keys
    if not key.startswith('sk-ant-'):
        return False
    
    if len(key) < 20:  # Minimum reasonable length
        return False
    
    return True


def estimate_tokens(text: str) -> int:
    """
    Estimate the number of tokens in a text string.
    
    This is a rough approximation based on word count and character count.
    For production use, consider using a proper tokenizer.
    
    Args:
        text: Input text
        
    Returns:
        Estimated number of tokens
    """
    if not text:
        return 0
    
    # Rough estimation: 1 token ≈ 4 characters for English text
    char_estimate = len(text) / 4
    
    # Alternative estimation: 1 token ≈ 0.75 words
    word_estimate = len(text.split()) / 0.75
    
    # Take the maximum of both estimates for safety
    return int(max(char_estimate, word_estimate))


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """
    Split text into chunks with optional overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Maximum size of each chunk in characters
        overlap: Number of characters to overlap between chunks
        
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # If this isn't the last chunk, try to break at a word boundary
        if end < len(text):
            # Look for the last space within the chunk
            space_pos = text.rfind(' ', start, end)
            if space_pos > start:
                end = space_pos
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start position, accounting for overlap
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks


def save_json(data: Any, filepath: Union[str, Path], indent: int = 2) -> None:
    """
    Save data to a JSON file with error handling.
    
    Args:
        data: Data to save
        filepath: Path to save the file
        indent: JSON indentation level
    """
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
    except Exception as e:
        raise RuntimeError(f"Failed to save JSON to {filepath}: {e}")


def load_json(filepath: Union[str, Path]) -> Any:
    """
    Load data from a JSON file with error handling.
    
    Args:
        filepath: Path to the JSON file
        
    Returns:
        Loaded data
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {filepath}: {e}")
    except Exception as e:
        raise RuntimeError(f"Failed to load JSON from {filepath}: {e}")


def create_hash(text: str) -> str:
    """
    Create a hash of the input text for caching or deduplication.
    
    Args:
        text: Input text
        
    Returns:
        SHA-256 hash of the text
    """
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def format_execution_time(seconds: float) -> str:
    """
    Format execution time in a human-readable way.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 1:
        return f"{seconds*1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"


def create_directory(path: Union[str, Path], exist_ok: bool = True) -> Path:
    """
    Create a directory with error handling.
    
    Args:
        path: Directory path to create
        exist_ok: Whether to ignore if directory already exists
        
    Returns:
        Path object for the created directory
    """
    path_obj = Path(path)
    try:
        path_obj.mkdir(parents=True, exist_ok=exist_ok)
        return path_obj
    except Exception as e:
        raise RuntimeError(f"Failed to create directory {path}: {e}")


def get_file_size(filepath: Union[str, Path]) -> int:
    """
    Get the size of a file in bytes.
    
    Args:
        filepath: Path to the file
        
    Returns:
        File size in bytes
    """
    try:
        return Path(filepath).stat().st_size
    except FileNotFoundError:
        return 0
    except Exception as e:
        raise RuntimeError(f"Failed to get file size for {filepath}: {e}")


def format_file_size(bytes_size: int) -> str:
    """
    Format file size in human-readable units.
    
    Args:
        bytes_size: Size in bytes
        
    Returns:
        Formatted size string
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.1f} PB"


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, name: str = "Operation", logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        elapsed = self.elapsed_time
        
        if self.logger:
            self.logger.info(f"{self.name} completed in {format_execution_time(elapsed)}")
        else:
            print(f"{self.name} completed in {format_execution_time(elapsed)}")
    
    @property
    def elapsed_time(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        
        end = self.end_time or time.time()
        return end - self.start_time


class RateLimiter:
    """Simple rate limiter for API calls."""
    
    def __init__(self, max_calls: int, time_window: float):
        """
        Initialize rate limiter.
        
        Args:
            max_calls: Maximum number of calls allowed
            time_window: Time window in seconds
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls = []
    
    def can_make_call(self) -> bool:
        """Check if a call can be made without exceeding the rate limit."""
        now = time.time()
        
        # Remove old calls outside the time window
        self.calls = [call_time for call_time in self.calls if now - call_time < self.time_window]
        
        return len(self.calls) < self.max_calls
    
    def make_call(self) -> bool:
        """
        Attempt to make a call.
        
        Returns:
            True if call was allowed, False if rate limited
        """
        if self.can_make_call():
            self.calls.append(time.time())
            return True
        return False
    
    def wait_time(self) -> float:
        """Get the time to wait before the next call can be made."""
        if self.can_make_call():
            return 0.0
        
        now = time.time()
        oldest_call = min(self.calls)
        return self.time_window - (now - oldest_call)


def retry_with_backoff(func, max_retries: int = 3, base_delay: float = 1.0, 
                      max_delay: float = 60.0, backoff_factor: float = 2.0):
    """
    Retry a function with exponential backoff.
    
    Args:
        func: Function to retry
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries
        max_delay: Maximum delay between retries
        backoff_factor: Factor to multiply delay by each retry
        
    Returns:
        Result of the function call
        
    Raises:
        The last exception if all retries fail
    """
    def wrapper(*args, **kwargs):
        last_exception = None
        delay = base_delay
        
        for attempt in range(max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                
                if attempt == max_retries:
                    break
                
                time.sleep(min(delay, max_delay))
                delay *= backoff_factor
        
        raise last_exception
    
    return wrapper


def validate_config(config: Dict[str, Any], required_fields: List[str]) -> List[str]:
    """
    Validate configuration dictionary.
    
    Args:
        config: Configuration dictionary to validate
        required_fields: List of required field names
        
    Returns:
        List of missing or invalid fields
    """
    errors = []
    
    for field in required_fields:
        if field not in config:
            errors.append(f"Missing required field: {field}")
        elif config[field] is None:
            errors.append(f"Field cannot be None: {field}")
    
    return errors