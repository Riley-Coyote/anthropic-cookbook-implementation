# AWS Bedrock Finetuning Pipeline

A comprehensive, production-ready implementation for finetuning models using AWS Bedrock, based on the Anthropic Cookbook for model customization and optimization.

## Features

- **Dataset Preparation**: Automatic validation and format conversion (JSONL, Parquet)
- **Training Management**: Complete job lifecycle management with progress monitoring
- **Hyperparameter Optimization**: Random and grid search optimization strategies
- **Model Evaluation**: Comprehensive metrics including accuracy, perplexity, BLEU, and ROUGE scores
- **Deployment Automation**: Streamlined deployment with traffic management
- **A/B Testing**: Built-in support for model comparison and testing
- **Cost Estimation**: Detailed cost analysis for training and inference
- **Rollback Capabilities**: Safe model version management and rollback
- **Mock Client**: Full testing environment without AWS dependencies

## Quick Start

### Installation

```python
# Install required dependencies
pip install pandas numpy boto3

# Optional: For enhanced data processing
pip install pyarrow  # For Parquet support
```

### Basic Usage

```python
from aws_bedrock_finetuning import BedrockFineTuning, TrainingConfig, ModelType

# Initialize the finetuning pipeline
finetuner = BedrockFineTuning(region_name="us-east-1", use_mock=True)

# Prepare your dataset
training_data = [
    {"prompt": "What is machine learning?", "completion": "Machine learning is a subset of AI..."},
    {"prompt": "Explain neural networks", "completion": "Neural networks are computing systems..."},
    # Add more training examples...
]

# Convert and validate dataset
dataset_path = Path("training_data.jsonl")
success, errors = finetuner.prepare_dataset(training_data, dataset_path, "jsonl")

if success:
    print("Dataset prepared successfully!")
else:
    print(f"Dataset preparation failed: {errors}")

# Create training configuration
config = TrainingConfig(
    model_name=ModelType.CLAUDE_3_HAIKU.value,
    training_data_s3_uri="s3://my-bucket/training_data.jsonl",
    validation_data_s3_uri="s3://my-bucket/validation_data.jsonl",
    output_s3_uri="s3://my-bucket/output/",
    hyperparameters={
        "learning_rate": 0.0001,
        "batch_size": 8,
        "epochs": 3
    }
)

# Get cost estimate
cost_estimate = finetuner.get_cost_estimate(
    dataset_size=len(training_data),
    epochs=3,
    expected_monthly_tokens=100000
)
print(f"Estimated first-year cost: ${cost_estimate['total_first_year']:.2f}")

# Create training job with hyperparameter optimization
job_id = finetuner.create_training_job(
    job_name="my-custom-model",
    config=config,
    optimize_hyperparameters=True
)
print(f"Training job created: {job_id}")

# Monitor training progress
job = finetuner.get_job_status(job_id)
print(f"Job status: {job.status.value}")
print(f"Progress: {job.training_progress:.1f}%")
print(f"Current metrics: {job.metrics}")
```

## Advanced Features

### Hyperparameter Optimization

```python
from aws_bedrock_finetuning import HyperparameterOptimizer

optimizer = HyperparameterOptimizer()

# Random search optimization
base_config = {
    "learning_rate": 0.0001,
    "batch_size": 8,
    "epochs": 3
}

optimized_params = optimizer.suggest_hyperparameters(base_config, "random")
print(f"Optimized hyperparameters: {optimized_params}")

# Grid search optimization
grid_params = optimizer.suggest_hyperparameters(base_config, "grid")
print(f"Grid search suggestion: {grid_params}")
```

### Model Evaluation

```python
# Evaluate a single model
test_data = [
    {"prompt": "Test question", "completion": "Expected answer"},
    # More test examples...
]

evaluation_result = finetuner.evaluate_model("model-123", test_data)
print(f"Accuracy: {evaluation_result.accuracy:.3f}")
print(f"BLEU Score: {evaluation_result.bleu_score:.3f}")
print(f"ROUGE Scores: {evaluation_result.rouge_scores}")

# Compare multiple models
model_ids = ["model-a", "model-b", "model-c"]
comparison_results = finetuner.compare_models(model_ids)

for model_id, result in comparison_results.items():
    print(f"{model_id}: Accuracy={result.accuracy:.3f}, BLEU={result.bleu_score:.3f}")
```

### A/B Testing

```python
# Set up A/B test between two models
model_a_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/model-a"
model_b_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/model-b"

ab_test = finetuner.setup_ab_test(
    model_a_arn=model_a_arn,
    model_b_arn=model_b_arn,
    traffic_split=(70.0, 30.0)  # 70% to model A, 30% to model B
)

print(f"A/B test created: {ab_test['test_id']}")
print(f"Traffic split: {ab_test['model_a']['traffic_percentage']}% / {ab_test['model_b']['traffic_percentage']}%")
```

### Deployment and Rollback

```python
# Deploy a model
model_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/my-model"
deployment_info = finetuner.deploy_model(
    model_arn=model_arn,
    endpoint_name="production-endpoint",
    traffic_percentage=100.0
)

print(f"Model deployed to: {deployment_info['endpoint_url']}")

# Rollback if needed
previous_model_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/previous-model"
rollback_info = finetuner.rollback_model(
    current_model_arn=model_arn,
    previous_model_arn=previous_model_arn
)

print(f"Rollback initiated: {rollback_info['rollback_id']}")
```

### Dataset Format Conversion

```python
from aws_bedrock_finetuning import DatasetValidator
import pandas as pd

validator = DatasetValidator()

# Convert CSV to JSONL
csv_data = pd.read_csv("training_data.csv")
jsonl_path = Path("training_data.jsonl")
success = validator.convert_to_jsonl(csv_data, jsonl_path)

# Convert to Parquet
parquet_path = Path("training_data.parquet")
success = validator.convert_to_parquet(csv_data, parquet_path)

# Validate JSONL format
is_valid, errors = validator.validate_jsonl_format(jsonl_path)
if not is_valid:
    print(f"Validation errors: {errors}")
```

## Configuration Options

### TrainingConfig Parameters

```python
config = TrainingConfig(
    model_name="anthropic.claude-3-haiku-20240307-v1:0",  # Base model to finetune
    training_data_s3_uri="s3://bucket/train.jsonl",        # Training data location
    validation_data_s3_uri="s3://bucket/val.jsonl",        # Optional validation data
    output_s3_uri="s3://bucket/output/",                   # Model output location
    hyperparameters={                                      # Training hyperparameters
        "learning_rate": 0.0001,
        "batch_size": 8,
        "epochs": 3,
        "warmup_steps": 100,
        "weight_decay": 0.01
    },
    tags={"project": "my-project", "env": "production"},   # Resource tags
    max_training_time=3600,                                # Max training time (seconds)
    early_stopping_enabled=True                            # Enable early stopping
)
```

### Supported Model Types

```python
from aws_bedrock_finetuning import ModelType

# Available models for finetuning
ModelType.CLAUDE_3_HAIKU    # anthropic.claude-3-haiku-20240307-v1:0
ModelType.CLAUDE_3_SONNET   # anthropic.claude-3-sonnet-20240229-v1:0
ModelType.CLAUDE_3_OPUS     # anthropic.claude-3-opus-20240229-v1:0
```

## Cost Estimation

The pipeline provides detailed cost estimation for both training and inference:

```python
# Get comprehensive cost estimate
cost_estimate = finetuner.get_cost_estimate(
    dataset_size=10000,           # Number of training examples
    epochs=3,                     # Training epochs
    expected_monthly_tokens=50000 # Expected monthly inference tokens
)

print("Cost Breakdown:")
print(f"Training: ${cost_estimate['training']['total_cost_usd']:.2f}")
print(f"Monthly inference: ${cost_estimate['inference']['monthly_cost_usd']:.2f}")
print(f"First year total: ${cost_estimate['total_first_year']:.2f}")
```

## Testing

The implementation includes a comprehensive test suite with 15+ test cases covering all functionality:

```bash
# Run all tests
python test_aws_bedrock_finetuning.py

# Run specific test class
python -m unittest test_aws_bedrock_finetuning.TestBedrockFineTuning

# Run with verbose output
python -m unittest -v test_aws_bedrock_finetuning
```

### Test Coverage

- ✅ Dataset validation and format conversion
- ✅ Hyperparameter optimization (random and grid search)
- ✅ Model evaluation metrics
- ✅ Cost estimation accuracy
- ✅ Training job lifecycle management
- ✅ A/B testing setup and configuration
- ✅ Deployment and rollback procedures
- ✅ Error handling and edge cases
- ✅ Integration testing
- ✅ Mock client functionality

## Error Handling

The pipeline includes comprehensive error handling:

```python
try:
    job_id = finetuner.create_training_job("my-job", config)
except Exception as e:
    logger.error(f"Training job creation failed: {str(e)}")
    # Handle error appropriately

# Check for validation errors
success, errors = finetuner.prepare_dataset(data, path, "jsonl")
if not success:
    for error in errors:
        print(f"Validation error: {error}")
```

## Best Practices

### Data Preparation

1. **Validate your data**: Always validate JSONL format before uploading to S3
2. **Balanced datasets**: Ensure your training data is balanced and representative
3. **Quality over quantity**: Better to have fewer high-quality examples than many poor ones

```python
# Good example
good_example = {
    "prompt": "Explain the concept of machine learning in simple terms",
    "completion": "Machine learning is a method of teaching computers to learn patterns from data without being explicitly programmed for every scenario. It's like teaching a child to recognize animals by showing them many pictures, rather than describing every feature of each animal."
}

# Poor example (too short, not informative)
poor_example = {
    "prompt": "ML?",
    "completion": "AI stuff"
}
```

### Hyperparameter Tuning

1. **Start with defaults**: Begin with the provided default hyperparameters
2. **Systematic optimization**: Use the built-in optimization features
3. **Monitor metrics**: Watch training metrics to detect overfitting

```python
# Enable optimization for better results
job_id = finetuner.create_training_job(
    job_name="optimized-model",
    config=config,
    optimize_hyperparameters=True  # Enable automatic optimization
)
```

### Cost Management

1. **Estimate before training**: Always get cost estimates before starting
2. **Monitor progress**: Use early stopping to prevent excessive costs
3. **Clean up resources**: Regularly clean up old training jobs

```python
# Regular cleanup to manage costs
cleanup_stats = finetuner.cleanup_resources(older_than_days=30)
print(f"Cleaned up {cleanup_stats['jobs_cleaned']} old jobs")
```

### Production Deployment

1. **Evaluate before deploying**: Always evaluate models before production deployment
2. **Use A/B testing**: Test new models against existing ones
3. **Have rollback ready**: Maintain previous model versions for rollback

```python
# Safe deployment pattern
evaluation = finetuner.evaluate_model(new_model_arn, test_data)
if evaluation.accuracy > 0.85:  # Your threshold
    # Deploy with A/B test first
    ab_test = finetuner.setup_ab_test(current_model, new_model, (80.0, 20.0))
    # Monitor metrics, then full deployment if successful
else:
    print("Model doesn't meet quality threshold")
```

## Troubleshooting

### Common Issues

1. **Dataset validation failures**: Check JSON format and required fields
2. **Training job failures**: Verify S3 permissions and bucket access
3. **High costs**: Use smaller datasets for testing, optimize hyperparameters
4. **Slow training**: Consider using larger instance types or reducing data size

### Debug Mode

Enable detailed logging for troubleshooting:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

finetuner = BedrockFineTuning(use_mock=True)
# All operations will now include detailed logging
```

## API Reference

### BedrockFineTuning Class

Main class providing all finetuning functionality.

#### Methods

- `prepare_dataset(data, output_path, format_type)`: Prepare and validate dataset
- `create_training_job(job_name, config, optimize_hyperparameters)`: Create training job
- `get_job_status(job_id)`: Get current job status and metrics
- `list_training_jobs()`: List all training jobs
- `stop_training_job(job_id)`: Stop a running training job
- `evaluate_model(model_id, test_data)`: Evaluate model performance
- `compare_models(model_ids)`: Compare multiple models
- `deploy_model(model_arn, endpoint_name, traffic_percentage)`: Deploy model
- `setup_ab_test(model_a_arn, model_b_arn, traffic_split)`: Set up A/B testing
- `rollback_model(current_model_arn, previous_model_arn)`: Rollback deployment
- `get_cost_estimate(dataset_size, epochs, expected_monthly_tokens)`: Get cost estimates
- `cleanup_resources(older_than_days)`: Clean up old resources

### Data Classes

- `TrainingConfig`: Configuration for training jobs
- `TrainingJob`: Training job information and status
- `EvaluationResult`: Model evaluation results

### Enums

- `JobStatus`: Training job status (PENDING, RUNNING, COMPLETED, FAILED, STOPPED)
- `ModelType`: Supported model types for finetuning

## Contributing

When contributing to this implementation:

1. Follow the existing code structure and patterns
2. Add comprehensive tests for new features
3. Update documentation for any API changes
4. Ensure backward compatibility where possible

## License

This implementation is based on the Anthropic Cookbook and follows its licensing terms.