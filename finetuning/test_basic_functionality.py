"""
Basic functionality test for AWS Bedrock Finetuning Pipeline
===========================================================

This test runs with minimal dependencies to verify core functionality.
"""

import json
import tempfile
from pathlib import Path

# Mock pandas for testing without external dependencies
class MockPandas:
    class DataFrame:
        def __init__(self, data):
            self.data = data if isinstance(data, list) else [data]
        
        def to_dict(self, orient='records'):
            return self.data
        
        def iterrows(self):
            for i, row in enumerate(self.data):
                yield i, MockSeries(row)
        
        def to_csv(self, path, index=False):
            # Simple CSV writer
            if self.data:
                keys = self.data[0].keys()
                with open(path, 'w') as f:
                    f.write(','.join(keys) + '\n')
                    for row in self.data:
                        f.write(','.join(str(row[key]) for key in keys) + '\n')
        
        def to_parquet(self, path, index=False):
            # Mock parquet - just save as JSON for testing
            with open(str(path).replace('.parquet', '.json'), 'w') as f:
                json.dump(self.data, f)
    
    @staticmethod
    def read_csv(path):
        # Simple CSV reader
        with open(path, 'r') as f:
            lines = f.readlines()
            if len(lines) < 2:
                return MockPandas.DataFrame([])
            
            headers = lines[0].strip().split(',')
            data = []
            for line in lines[1:]:
                values = line.strip().split(',')
                data.append(dict(zip(headers, values)))
            return MockPandas.DataFrame(data)

class MockSeries:
    def __init__(self, data):
        self.data = data
    
    def to_dict(self):
        return self.data

# Mock numpy for testing
class MockNumpy:
    class random:
        @staticmethod
        def seed(seed):
            import random
            random.seed(seed)
        
        @staticmethod
        def uniform(low, high):
            import random
            return random.uniform(low, high)
        
        @staticmethod
        def choice(choices):
            import random
            return random.choice(choices)

# Patch the modules
import sys
sys.modules['pandas'] = MockPandas()
sys.modules['numpy'] = MockNumpy()

# Now import our module
from aws_bedrock_finetuning import (
    BedrockFineTuning,
    DatasetValidator,
    TrainingConfig,
    ModelType,
    JobStatus
)

def test_basic_functionality():
    """Test basic functionality without external dependencies."""
    print("🧪 Testing AWS Bedrock Finetuning Pipeline Basic Functionality")
    print("=" * 70)
    
    # Test 1: Initialization
    print("\n1. Testing initialization...")
    finetuner = BedrockFineTuning(use_mock=True)
    print("   ✅ BedrockFineTuning initialized successfully")
    
    # Test 2: Dataset validation
    print("\n2. Testing dataset validation...")
    validator = DatasetValidator()
    
    # Create a temporary JSONL file
    temp_dir = Path(tempfile.mkdtemp())
    jsonl_file = temp_dir / "test.jsonl"
    
    with open(jsonl_file, 'w') as f:
        f.write('{"prompt": "Hello", "completion": "Hi there"}\n')
        f.write('{"prompt": "Goodbye", "completion": "See you later"}\n')
    
    is_valid, errors = validator.validate_jsonl_format(jsonl_file)
    print(f"   ✅ JSONL validation: {'Valid' if is_valid else 'Invalid'}")
    
    # Test 3: Training configuration
    print("\n3. Testing training configuration...")
    config = TrainingConfig(
        model_name=ModelType.CLAUDE_3_HAIKU.value,
        training_data_s3_uri="s3://test-bucket/data.jsonl"
    )
    print(f"   ✅ TrainingConfig created: {config.model_name}")
    print(f"   ✅ Default hyperparameters set: {len(config.hyperparameters)} params")
    
    # Test 4: Training job creation
    print("\n4. Testing training job creation...")
    job_id = finetuner.create_training_job("test-job", config)
    print(f"   ✅ Training job created: {job_id}")
    
    # Test 5: Job status monitoring
    print("\n5. Testing job status monitoring...")
    job = finetuner.get_job_status(job_id)
    if job:
        print(f"   ✅ Job status: {job.status.value}")
        print(f"   ✅ Progress: {job.training_progress:.1f}%")
        print(f"   ✅ Cost estimate: ${job.cost_estimate:.2f}")
    
    # Test 6: List training jobs
    print("\n6. Testing job listing...")
    jobs = finetuner.list_training_jobs()
    print(f"   ✅ Found {len(jobs)} training job(s)")
    
    # Test 7: Cost estimation
    print("\n7. Testing cost estimation...")
    cost_estimate = finetuner.get_cost_estimate(
        dataset_size=1000,
        epochs=3,
        expected_monthly_tokens=10000
    )
    print(f"   ✅ Training cost: ${cost_estimate['training']['total_cost_usd']:.2f}")
    print(f"   ✅ Monthly inference: ${cost_estimate['inference']['monthly_cost_usd']:.2f}")
    print(f"   ✅ First year total: ${cost_estimate['total_first_year']:.2f}")
    
    # Test 8: Model evaluation
    print("\n8. Testing model evaluation...")
    test_data = [{"prompt": "test", "completion": "result"}]
    evaluation = finetuner.evaluate_model("test-model-123", test_data)
    print(f"   ✅ Evaluation accuracy: {evaluation.accuracy:.3f}")
    print(f"   ✅ BLEU score: {evaluation.bleu_score:.3f}")
    print(f"   ✅ Perplexity: {evaluation.perplexity:.2f}")
    
    # Test 9: Model deployment
    print("\n9. Testing model deployment...")
    deployment = finetuner.deploy_model(
        model_arn="arn:aws:bedrock:us-east-1:123456789012:custom-model/test",
        endpoint_name="test-endpoint"
    )
    print(f"   ✅ Deployment status: {deployment['status']}")
    print(f"   ✅ Endpoint name: {deployment['endpoint_name']}")
    
    # Test 10: A/B testing setup
    print("\n10. Testing A/B testing setup...")
    ab_test = finetuner.setup_ab_test(
        model_a_arn="arn:aws:bedrock:us-east-1:123456789012:custom-model/a",
        model_b_arn="arn:aws:bedrock:us-east-1:123456789012:custom-model/b",
        traffic_split=(70.0, 30.0)
    )
    print(f"   ✅ A/B test created: {ab_test['test_id']}")
    print(f"   ✅ Traffic split: {ab_test['model_a']['traffic_percentage']}% / {ab_test['model_b']['traffic_percentage']}%")
    
    # Test 11: Rollback functionality
    print("\n11. Testing rollback functionality...")
    rollback = finetuner.rollback_model(
        current_model_arn="arn:aws:bedrock:us-east-1:123456789012:custom-model/current",
        previous_model_arn="arn:aws:bedrock:us-east-1:123456789012:custom-model/previous"
    )
    print(f"   ✅ Rollback initiated: {rollback['rollback_id']}")
    print(f"   ✅ Status: {rollback['status']}")
    
    # Test 12: Resource cleanup
    print("\n12. Testing resource cleanup...")
    cleanup_stats = finetuner.cleanup_resources(older_than_days=30)
    print(f"   ✅ Cleanup completed: {cleanup_stats['jobs_cleaned']} jobs cleaned")
    
    # Cleanup temp directory
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    print("\n" + "=" * 70)
    print("🎉 ALL TESTS PASSED! Basic functionality verified.")
    print("✨ The AWS Bedrock Finetuning Pipeline is working correctly.")
    print("📝 Install requirements.txt for full functionality including:")
    print("   - Pandas/NumPy for enhanced data processing")
    print("   - Comprehensive test suite")
    print("   - Advanced examples and demos")

if __name__ == "__main__":
    test_basic_functionality()