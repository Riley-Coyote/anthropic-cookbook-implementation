"""Batch Processing with Message Batches API.

This module provides a production-ready interface for processing large volumes
of Messages requests asynchronously and cost-effectively using Anthropic's
Message Batches API.
"""

import time
import logging
import json
from typing import List, Dict, Optional, Any, Callable, Union
from dataclasses import dataclass, asdict
from enum import Enum
import anthropic
from anthropic.types.beta.messages import BetaMessageBatch


class BatchStatus(Enum):
    """Batch processing status enumeration."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    ENDED = "ended"
    CANCELED = "canceled"
    EXPIRED = "expired"


@dataclass
class BatchRequest:
    """Represents a single request in a batch."""
    custom_id: str
    model: str
    messages: List[Dict[str, Any]]
    max_tokens: int = 1024
    system: Optional[str] = None
    temperature: float = 0.1
    top_p: float = 1.0
    metadata: Optional[Dict[str, Any]] = None
    
    def to_api_format(self) -> Dict[str, Any]:
        """Convert to API request format."""
        params = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self.messages,
            "temperature": self.temperature,
            "top_p": self.top_p
        }
        
        if self.system:
            params["system"] = self.system
            
        return {
            "custom_id": self.custom_id,
            "params": params
        }


@dataclass
class BatchResult:
    """Represents the result of a batch request."""
    custom_id: str
    result_type: str  # "succeeded", "errored", "canceled", "expired"
    content: Optional[str] = None
    error: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass 
class BatchSummary:
    """Summary of batch processing results."""
    batch_id: str
    status: BatchStatus
    total_requests: int
    succeeded: int
    errored: int
    canceled: int
    expired: int
    processing: int
    created_at: str
    ended_at: Optional[str] = None
    expires_at: Optional[str] = None
    total_execution_time: Optional[float] = None
    average_request_time: Optional[float] = None


class BatchProcessor:
    """Production-ready batch processor for Anthropic Messages API.
    
    This class provides comprehensive batch processing capabilities with:
    - Request validation and formatting
    - Batch monitoring with configurable polling
    - Result processing and error handling
    - Performance metrics and logging
    - Retry logic for failed operations
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: str = "claude-3-5-sonnet-20241022",
        polling_interval: float = 5.0,
        max_poll_time: float = 3600.0,
        logger: Optional[logging.Logger] = None
    ):
        """Initialize the batch processor.
        
        Args:
            api_key: Anthropic API key. If None, reads from environment.
            default_model: Default model for requests.
            polling_interval: Seconds between status checks.
            max_poll_time: Maximum time to wait for batch completion.
            logger: Optional logger instance.
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.default_model = default_model
        self.polling_interval = polling_interval
        self.max_poll_time = max_poll_time
        self.logger = logger or logging.getLogger(__name__)
    
    def create_request(
        self,
        custom_id: str,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        **kwargs
    ) -> BatchRequest:
        """Create a batch request.
        
        Args:
            custom_id: Unique identifier for this request.
            messages: List of message dictionaries.
            model: Model to use (defaults to default_model).
            **kwargs: Additional parameters.
            
        Returns:
            BatchRequest object.
        """
        return BatchRequest(
            custom_id=custom_id,
            model=model or self.default_model,
            messages=messages,
            **kwargs
        )
    
    def create_simple_request(
        self,
        custom_id: str,
        prompt: str,
        system: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> BatchRequest:
        """Create a simple text-based batch request.
        
        Args:
            custom_id: Unique identifier.
            prompt: User prompt text.
            system: Optional system prompt.
            model: Model to use.
            **kwargs: Additional parameters.
            
        Returns:
            BatchRequest object.
        """
        messages = [{"role": "user", "content": prompt}]
        
        return BatchRequest(
            custom_id=custom_id,
            model=model or self.default_model,
            messages=messages,
            system=system,
            **kwargs
        )
    
    def validate_requests(self, requests: List[BatchRequest]) -> None:
        """Validate batch requests.
        
        Args:
            requests: List of requests to validate.
            
        Raises:
            ValueError: If validation fails.
        """
        if not requests:
            raise ValueError("Request list cannot be empty")
        
        if len(requests) > 10000:  # API limit
            raise ValueError("Batch size cannot exceed 10,000 requests")
        
        custom_ids = set()
        for request in requests:
            if not request.custom_id:
                raise ValueError("All requests must have a custom_id")
            
            if request.custom_id in custom_ids:
                raise ValueError(f"Duplicate custom_id: {request.custom_id}")
            
            custom_ids.add(request.custom_id)
            
            if not request.messages:
                raise ValueError(f"Request {request.custom_id} has no messages")
            
            if request.max_tokens < 1 or request.max_tokens > 8192:
                raise ValueError(f"Request {request.custom_id} has invalid max_tokens")
    
    def submit_batch(self, requests: List[BatchRequest]) -> str:
        """Submit a batch for processing.
        
        Args:
            requests: List of batch requests.
            
        Returns:
            Batch ID string.
            
        Raises:
            ValueError: If requests are invalid.
            Exception: If API call fails.
        """
        try:
            self.validate_requests(requests)
            
            # Convert to API format
            api_requests = [req.to_api_format() for req in requests]
            
            self.logger.info(f"Submitting batch with {len(requests)} requests")
            
            # Submit batch
            response = self.client.beta.messages.batches.create(requests=api_requests)
            
            self.logger.info(f"Batch submitted successfully: {response.id}")
            return response.id
            
        except Exception as e:
            self.logger.error(f"Failed to submit batch: {str(e)}")
            raise
    
    def get_batch_status(self, batch_id: str) -> BatchSummary:
        """Get current batch status.
        
        Args:
            batch_id: The batch ID.
            
        Returns:
            BatchSummary object.
        """
        try:
            batch = self.client.beta.messages.batches.retrieve(batch_id)
            
            return BatchSummary(
                batch_id=batch.id,
                status=BatchStatus(batch.processing_status),
                total_requests=(
                    batch.request_counts.succeeded +
                    batch.request_counts.errored +
                    batch.request_counts.canceled +
                    batch.request_counts.expired +
                    batch.request_counts.processing
                ),
                succeeded=batch.request_counts.succeeded,
                errored=batch.request_counts.errored,
                canceled=batch.request_counts.canceled,
                expired=batch.request_counts.expired,
                processing=batch.request_counts.processing,
                created_at=str(batch.created_at),
                ended_at=str(batch.ended_at) if batch.ended_at else None,
                expires_at=str(batch.expires_at) if batch.expires_at else None
            )
            
        except Exception as e:
            self.logger.error(f"Failed to get batch status: {str(e)}")
            raise
    
    def monitor_batch(
        self,
        batch_id: str,
        callback: Optional[Callable[[BatchSummary], None]] = None
    ) -> BatchSummary:
        """Monitor batch until completion.
        
        Args:
            batch_id: The batch ID to monitor.
            callback: Optional callback for status updates.
            
        Returns:
            Final BatchSummary.
            
        Raises:
            TimeoutError: If batch doesn't complete within max_poll_time.
        """
        start_time = time.time()
        
        while True:
            summary = self.get_batch_status(batch_id)
            
            if callback:
                callback(summary)
            
            self.logger.debug(f"Batch {batch_id} status: {summary.status.value}")
            
            if summary.status == BatchStatus.ENDED:
                summary.total_execution_time = time.time() - start_time
                return summary
            
            if summary.status in [BatchStatus.CANCELED, BatchStatus.EXPIRED]:
                self.logger.warning(f"Batch {batch_id} finished with status: {summary.status.value}")
                return summary
            
            # Check timeout
            if time.time() - start_time > self.max_poll_time:
                raise TimeoutError(f"Batch monitoring timed out after {self.max_poll_time} seconds")
            
            time.sleep(self.polling_interval)
    
    def get_results(self, batch_id: str) -> List[BatchResult]:
        """Retrieve all results from a completed batch.
        
        Args:
            batch_id: The batch ID.
            
        Returns:
            List of BatchResult objects.
        """
        try:
            results = []
            
            self.logger.info(f"Retrieving results for batch {batch_id}")
            
            for result in self.client.beta.messages.batches.results(batch_id):
                batch_result = BatchResult(
                    custom_id=result.custom_id,
                    result_type=result.result.type
                )
                
                if result.result.type == "succeeded":
                    # Extract content and token usage
                    message = result.result.message
                    batch_result.content = message.content[0].text if message.content else ""
                    batch_result.input_tokens = message.usage.input_tokens if hasattr(message, 'usage') else None
                    batch_result.output_tokens = message.usage.output_tokens if hasattr(message, 'usage') else None
                
                elif result.result.type == "errored":
                    batch_result.error = str(result.result.error) if hasattr(result.result, 'error') else "Unknown error"
                
                results.append(batch_result)
            
            self.logger.info(f"Retrieved {len(results)} results")
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve results: {str(e)}")
            raise
    
    def process_batch(
        self,
        requests: List[BatchRequest],
        monitor: bool = True,
        callback: Optional[Callable[[BatchSummary], None]] = None
    ) -> Tuple[BatchSummary, List[BatchResult]]:
        """Complete batch processing workflow.
        
        Args:
            requests: List of batch requests.
            monitor: Whether to monitor until completion.
            callback: Optional callback for monitoring updates.
            
        Returns:
            Tuple of (final_summary, results).
        """
        try:
            # Submit batch
            batch_id = self.submit_batch(requests)
            
            if not monitor:
                summary = self.get_batch_status(batch_id)
                return summary, []
            
            # Monitor until completion
            summary = self.monitor_batch(batch_id, callback)
            
            # Get results if completed successfully
            results = []
            if summary.status == BatchStatus.ENDED:
                results = self.get_results(batch_id)
                
                # Calculate performance metrics
                if results:
                    successful_results = [r for r in results if r.result_type == "succeeded"]
                    if successful_results and summary.total_execution_time:
                        summary.average_request_time = summary.total_execution_time / len(successful_results)
            
            return summary, results
            
        except Exception as e:
            self.logger.error(f"Batch processing failed: {str(e)}")
            raise
    
    def cancel_batch(self, batch_id: str) -> bool:
        """Cancel a running batch.
        
        Args:
            batch_id: The batch ID to cancel.
            
        Returns:
            True if cancellation was initiated successfully.
        """
        try:
            self.client.beta.messages.batches.cancel(batch_id)
            self.logger.info(f"Batch {batch_id} cancellation requested")
            return True
        except Exception as e:
            self.logger.error(f"Failed to cancel batch {batch_id}: {str(e)}")
            return False
    
    def export_results(self, results: List[BatchResult], filepath: str, format: str = "json") -> None:
        """Export batch results to file.
        
        Args:
            results: List of batch results.
            filepath: Output file path.
            format: Export format ("json" or "csv").
        """
        try:
            if format.lower() == "json":
                with open(filepath, 'w') as f:
                    json.dump([asdict(result) for result in results], f, indent=2)
            
            elif format.lower() == "csv":
                import csv
                with open(filepath, 'w', newline='') as f:
                    if results:
                        writer = csv.DictWriter(f, fieldnames=asdict(results[0]).keys())
                        writer.writeheader()
                        for result in results:
                            writer.writerow(asdict(result))
            
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            self.logger.info(f"Results exported to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Failed to export results: {str(e)}")
            raise
    
    def get_performance_metrics(self, summary: BatchSummary, results: List[BatchResult]) -> Dict[str, Any]:
        """Calculate performance metrics for the batch.
        
        Args:
            summary: Batch summary.
            results: List of results.
            
        Returns:
            Dictionary containing performance metrics.
        """
        metrics = {
            "batch_id": summary.batch_id,
            "total_requests": summary.total_requests,
            "success_rate": (summary.succeeded / summary.total_requests * 100) if summary.total_requests > 0 else 0,
            "error_rate": (summary.errored / summary.total_requests * 100) if summary.total_requests > 0 else 0,
            "total_execution_time": summary.total_execution_time,
            "average_request_time": summary.average_request_time
        }
        
        if results:
            successful_results = [r for r in results if r.result_type == "succeeded"]
            
            if successful_results:
                input_tokens = [r.input_tokens for r in successful_results if r.input_tokens]
                output_tokens = [r.output_tokens for r in successful_results if r.output_tokens]
                
                metrics.update({
                    "total_input_tokens": sum(input_tokens) if input_tokens else 0,
                    "total_output_tokens": sum(output_tokens) if output_tokens else 0,
                    "average_input_tokens": sum(input_tokens) / len(input_tokens) if input_tokens else 0,
                    "average_output_tokens": sum(output_tokens) / len(output_tokens) if output_tokens else 0
                })
        
        return metrics