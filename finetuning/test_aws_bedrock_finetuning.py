"""
Test Suite for AWS Bedrock Finetuning Pipeline
==============================================

Comprehensive tests covering all functionality:
- Dataset preparation and validation
- Training job management
- Hyperparameter optimization
- Model evaluation
- Deployment automation
- A/B testing
- Cost estimation
- Rollback capabilities
"""

import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from aws_bedrock_finetuning import (
    BedrockFineTuning,
    DatasetValidator,
    HyperparameterOptimizer,
    ModelEvaluator,
    CostEstimator,
    TrainingConfig,
    TrainingJob,
    JobStatus,
    ModelType,
    EvaluationResult
)


class TestDatasetValidator(unittest.TestCase):
    """Test dataset validation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.validator = DatasetValidator()
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_validate_jsonl_format_valid(self):
        """Test validation of valid JSONL format."""
        # Create valid JSONL file
        jsonl_file = self.temp_dir / "valid.jsonl"
        with open(jsonl_file, 'w') as f:
            f.write('{"prompt": "Hello", "completion": "Hi there"}\n')
            f.write('{"prompt": "Goodbye", "completion": "See you later"}\n')
        
        is_valid, errors = self.validator.validate_jsonl_format(jsonl_file)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
    
    def test_validate_jsonl_format_invalid_json(self):
        """Test validation of invalid JSON in JSONL file."""
        # Create invalid JSONL file
        jsonl_file = self.temp_dir / "invalid.jsonl"
        with open(jsonl_file, 'w') as f:
            f.write('{"prompt": "Hello", "completion": "Hi there"}\n')
            f.write('invalid json line\n')
        
        is_valid, errors = self.validator.validate_jsonl_format(jsonl_file)
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        self.assertIn("Invalid JSON", errors[0])
    
    def test_validate_jsonl_format_missing_fields(self):
        """Test validation when required fields are missing."""
        # Create JSONL file with missing fields
        jsonl_file = self.temp_dir / "missing_fields.jsonl"
        with open(jsonl_file, 'w') as f:
            f.write('{"prompt": "Hello"}\n')  # Missing completion
            f.write('{"completion": "Hi there"}\n')  # Missing prompt
        
        is_valid, errors = self.validator.validate_jsonl_format(jsonl_file)
        self.assertFalse(is_valid)
        self.assertEqual(len(errors), 2)
    
    def test_validate_jsonl_format_nonexistent_file(self):
        """Test validation of non-existent file."""
        nonexistent_file = self.temp_dir / "nonexistent.jsonl"
        
        is_valid, errors = self.validator.validate_jsonl_format(nonexistent_file)
        self.assertFalse(is_valid)
        self.assertIn("does not exist", errors[0])
    
    def test_convert_to_jsonl_from_list(self):
        """Test converting list of dicts to JSONL."""
        data = [
            {"prompt": "Hello", "completion": "Hi there"},
            {"prompt": "Goodbye", "completion": "See you later"}
        ]
        
        output_path = self.temp_dir / "output.jsonl"
        success = self.validator.convert_to_jsonl(data, output_path)
        
        self.assertTrue(success)
        self.assertTrue(output_path.exists())
        
        # Verify content
        is_valid, errors = self.validator.validate_jsonl_format(output_path)
        self.assertTrue(is_valid)
    
    def test_convert_to_jsonl_from_dataframe(self):
        """Test converting DataFrame to JSONL."""
        df = pd.DataFrame([
            {"prompt": "Hello", "completion": "Hi there"},
            {"prompt": "Goodbye", "completion": "See you later"}
        ])
        
        output_path = self.temp_dir / "output.jsonl"
        success = self.validator.convert_to_jsonl(df, output_path)
        
        self.assertTrue(success)
        self.assertTrue(output_path.exists())
    
    def test_convert_to_parquet_from_list(self):
        """Test converting list of dicts to Parquet."""
        data = [
            {"prompt": "Hello", "completion": "Hi there"},
            {"prompt": "Goodbye", "completion": "See you later"}
        ]
        
        output_path = self.temp_dir / "output.parquet"
        success = self.validator.convert_to_parquet(data, output_path)
        
        self.assertTrue(success)
        self.assertTrue(output_path.exists())
    
    def test_convert_to_parquet_from_dataframe(self):
        """Test converting DataFrame to Parquet."""
        df = pd.DataFrame([
            {"prompt": "Hello", "completion": "Hi there"},
            {"prompt": "Goodbye", "completion": "See you later"}
        ])
        
        output_path = self.temp_dir / "output.parquet"
        success = self.validator.convert_to_parquet(df, output_path)
        
        self.assertTrue(success)
        self.assertTrue(output_path.exists())


class TestHyperparameterOptimizer(unittest.TestCase):
    """Test hyperparameter optimization functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.optimizer = HyperparameterOptimizer()
    
    def test_random_search_optimization(self):
        """Test random search hyperparameter optimization."""
        base_config = {
            "learning_rate": 0.0001,
            "batch_size": 8,
            "epochs": 3
        }
        
        optimized = self.optimizer.suggest_hyperparameters(base_config, "random")
        
        # Check that all required keys are present
        self.assertIn("learning_rate", optimized)
        self.assertIn("batch_size", optimized)
        self.assertIn("epochs", optimized)
        
        # Check that values are within expected ranges
        self.assertGreater(optimized["learning_rate"], 0)
        self.assertIn(optimized["batch_size"], [4, 8, 16, 32])
        self.assertIn(optimized["epochs"], [2, 3, 4, 5])
    
    def test_grid_search_optimization(self):
        """Test grid search hyperparameter optimization."""
        base_config = {
            "learning_rate": 0.0001,
            "batch_size": 8,
            "epochs": 3
        }
        
        optimized = self.optimizer.suggest_hyperparameters(base_config, "grid")
        
        # Check that all required keys are present
        self.assertIn("learning_rate", optimized)
        self.assertIn("batch_size", optimized)
        self.assertIn("epochs", optimized)
        
        # For grid search, first suggestion should be first combination
        self.assertEqual(optimized["learning_rate"], 0.00005)
        self.assertEqual(optimized["batch_size"], 4)
        self.assertEqual(optimized["epochs"], 2)
    
    def test_unknown_strategy_fallback(self):
        """Test fallback for unknown optimization strategy."""
        base_config = {
            "learning_rate": 0.0001,
            "batch_size": 8,
            "epochs": 3
        }
        
        optimized = self.optimizer.suggest_hyperparameters(base_config, "unknown")
        
        # Should return base config unchanged
        self.assertEqual(optimized, base_config)


class TestModelEvaluator(unittest.TestCase):
    """Test model evaluation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.evaluator = ModelEvaluator()
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        model_id = "test-model-123"
        test_data = [{"prompt": "test", "completion": "result"}]
        
        result = self.evaluator.evaluate_model(model_id, test_data)
        
        self.assertIsInstance(result, EvaluationResult)
        self.assertEqual(result.model_id, model_id)
        self.assertGreater(result.accuracy, 0.5)
        self.assertLess(result.accuracy, 1.0)
        self.assertGreater(result.perplexity, 1.0)
        self.assertGreater(result.bleu_score, 0.0)
        self.assertIn("rouge-1", result.rouge_scores)
        self.assertIn("rouge-2", result.rouge_scores)
        self.assertIn("rouge-l", result.rouge_scores)
    
    def test_evaluate_model_deterministic(self):
        """Test that model evaluation is deterministic for same model."""
        model_id = "test-model-123"
        test_data = []
        
        result1 = self.evaluator.evaluate_model(model_id, test_data)
        result2 = self.evaluator.evaluate_model(model_id, test_data)
        
        self.assertEqual(result1.accuracy, result2.accuracy)
        self.assertEqual(result1.perplexity, result2.perplexity)
        self.assertEqual(result1.bleu_score, result2.bleu_score)
    
    def test_compare_models(self):
        """Test model comparison functionality."""
        model_ids = ["model-a", "model-b", "model-c"]
        
        results = self.evaluator.compare_models(model_ids)
        
        self.assertEqual(len(results), 3)
        for model_id in model_ids:
            self.assertIn(model_id, results)
            self.assertIsInstance(results[model_id], EvaluationResult)
    
    def test_evaluation_caching(self):
        """Test that evaluation results are cached."""
        model_id = "test-model-cache"
        test_data = []
        
        # First evaluation
        result1 = self.evaluator.evaluate_model(model_id, test_data)
        self.assertIn(model_id, self.evaluator.evaluation_cache)
        
        # Second evaluation should use cache
        result2 = self.evaluator.evaluate_model(model_id, test_data)
        self.assertEqual(result1.accuracy, result2.accuracy)


class TestCostEstimator(unittest.TestCase):
    """Test cost estimation functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.cost_estimator = CostEstimator()
    
    def test_estimate_training_cost(self):
        """Test training cost estimation."""
        dataset_size = 10000
        epochs = 3
        
        estimate = self.cost_estimator.estimate_training_cost(dataset_size, epochs)
        
        self.assertIn("estimated_hours", estimate)
        self.assertIn("training_cost_usd", estimate)
        self.assertIn("storage_cost_usd", estimate)
        self.assertIn("total_cost_usd", estimate)
        
        self.assertGreater(estimate["estimated_hours"], 0)
        self.assertGreater(estimate["training_cost_usd"], 0)
        self.assertGreaterEqual(estimate["storage_cost_usd"], 0)
        self.assertGreater(estimate["total_cost_usd"], 0)
    
    def test_estimate_training_cost_with_hours(self):
        """Test training cost estimation with provided hours."""
        dataset_size = 5000
        epochs = 2
        estimated_hours = 1.5
        
        estimate = self.cost_estimator.estimate_training_cost(
            dataset_size, epochs, estimated_hours
        )
        
        self.assertEqual(estimate["estimated_hours"], estimated_hours)
        expected_training_cost = estimated_hours * self.cost_estimator.TRAINING_COST_PER_HOUR
        self.assertEqual(estimate["training_cost_usd"], expected_training_cost)
    
    def test_estimate_inference_cost(self):
        """Test inference cost estimation."""
        tokens_per_month = 100000
        
        estimate = self.cost_estimator.estimate_inference_cost(tokens_per_month)
        
        self.assertIn("tokens_per_month", estimate)
        self.assertIn("cost_per_1k_tokens", estimate)
        self.assertIn("monthly_cost_usd", estimate)
        self.assertIn("yearly_cost_usd", estimate)
        
        self.assertEqual(estimate["tokens_per_month"], tokens_per_month)
        expected_monthly = (tokens_per_month / 1000) * self.cost_estimator.INFERENCE_COST_PER_1K_TOKENS
        self.assertEqual(estimate["monthly_cost_usd"], expected_monthly)
        self.assertEqual(estimate["yearly_cost_usd"], expected_monthly * 12)


class TestTrainingConfig(unittest.TestCase):
    """Test TrainingConfig class."""
    
    def test_default_hyperparameters(self):
        """Test that default hyperparameters are set."""
        config = TrainingConfig(
            model_name="test-model",
            training_data_s3_uri="s3://bucket/data.jsonl"
        )
        
        # Check that default hyperparameters are set
        self.assertIn("learning_rate", config.hyperparameters)
        self.assertIn("batch_size", config.hyperparameters)
        self.assertIn("epochs", config.hyperparameters)
        self.assertIn("warmup_steps", config.hyperparameters)
        self.assertIn("weight_decay", config.hyperparameters)
    
    def test_custom_hyperparameters_preserved(self):
        """Test that custom hyperparameters are preserved."""
        custom_params = {
            "learning_rate": 0.0005,
            "batch_size": 16,
            "custom_param": "value"
        }
        
        config = TrainingConfig(
            model_name="test-model",
            training_data_s3_uri="s3://bucket/data.jsonl",
            hyperparameters=custom_params
        )
        
        # Custom params should be preserved
        self.assertEqual(config.hyperparameters["learning_rate"], 0.0005)
        self.assertEqual(config.hyperparameters["batch_size"], 16)
        self.assertEqual(config.hyperparameters["custom_param"], "value")
        
        # Defaults should be added for missing params
        self.assertIn("epochs", config.hyperparameters)
        self.assertIn("warmup_steps", config.hyperparameters)


class TestBedrockFineTuning(unittest.TestCase):
    """Test main BedrockFineTuning class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.finetuner = BedrockFineTuning(use_mock=True)
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization_with_mock(self):
        """Test initialization with mock client."""
        finetuner = BedrockFineTuning(use_mock=True)
        
        self.assertTrue(finetuner.use_mock)
        self.assertIsNotNone(finetuner.bedrock_client)
        self.assertIsNotNone(finetuner.validator)
        self.assertIsNotNone(finetuner.optimizer)
        self.assertIsNotNone(finetuner.evaluator)
        self.assertIsNotNone(finetuner.cost_estimator)
    
    def test_prepare_dataset_from_list(self):
        """Test dataset preparation from list."""
        data = [
            {"prompt": "Hello", "completion": "Hi there"},
            {"prompt": "Goodbye", "completion": "See you later"}
        ]
        
        output_path = self.temp_dir / "prepared.jsonl"
        success, errors = self.finetuner.prepare_dataset(data, output_path, "jsonl")
        
        self.assertTrue(success)
        self.assertEqual(len(errors), 0)
        self.assertTrue(output_path.exists())
    
    def test_prepare_dataset_from_csv_file(self):
        """Test dataset preparation from CSV file."""
        # Create a CSV file
        csv_path = self.temp_dir / "input.csv"
        df = pd.DataFrame([
            {"prompt": "Hello", "completion": "Hi there"},
            {"prompt": "Goodbye", "completion": "See you later"}
        ])
        df.to_csv(csv_path, index=False)
        
        output_path = self.temp_dir / "prepared.jsonl"
        success, errors = self.finetuner.prepare_dataset(str(csv_path), output_path, "jsonl")
        
        self.assertTrue(success)
        self.assertEqual(len(errors), 0)
        self.assertTrue(output_path.exists())
    
    def test_create_training_job(self):
        """Test training job creation."""
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://bucket/train.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        job_id = self.finetuner.create_training_job("test-job", config)
        
        self.assertIsNotNone(job_id)
        self.assertIn(job_id, self.finetuner.active_jobs)
        
        job = self.finetuner.active_jobs[job_id]
        self.assertEqual(job.job_name, "test-job")
        self.assertEqual(job.status, JobStatus.RUNNING)
        self.assertGreater(job.cost_estimate, 0)
    
    def test_create_training_job_with_optimization(self):
        """Test training job creation with hyperparameter optimization."""
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_SONNET.value,
            training_data_s3_uri="s3://bucket/train.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        original_lr = config.hyperparameters["learning_rate"]
        
        job_id = self.finetuner.create_training_job("test-job", config, optimize_hyperparameters=True)
        
        self.assertIsNotNone(job_id)
        
        job = self.finetuner.active_jobs[job_id]
        # Hyperparameters should have been optimized (may be different from original)
        self.assertIsNotNone(job.config.hyperparameters["learning_rate"])
    
    def test_get_job_status(self):
        """Test getting job status."""
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://bucket/train.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        job_id = self.finetuner.create_training_job("test-job", config)
        job = self.finetuner.get_job_status(job_id)
        
        self.assertIsNotNone(job)
        self.assertEqual(job.job_id, job_id)
        self.assertIsInstance(job.training_progress, float)
        self.assertGreaterEqual(job.training_progress, 0)
        self.assertLessEqual(job.training_progress, 100)
    
    def test_get_job_status_nonexistent(self):
        """Test getting status of non-existent job."""
        job = self.finetuner.get_job_status("nonexistent-job")
        self.assertIsNone(job)
    
    def test_list_training_jobs(self):
        """Test listing training jobs."""
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://bucket/train.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        # Create multiple jobs
        job_id1 = self.finetuner.create_training_job("job-1", config)
        job_id2 = self.finetuner.create_training_job("job-2", config)
        
        jobs = self.finetuner.list_training_jobs()
        
        self.assertEqual(len(jobs), 2)
        job_ids = [job.job_id for job in jobs]
        self.assertIn(job_id1, job_ids)
        self.assertIn(job_id2, job_ids)
    
    def test_stop_training_job(self):
        """Test stopping a training job."""
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://bucket/train.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        job_id = self.finetuner.create_training_job("test-job", config)
        success = self.finetuner.stop_training_job(job_id)
        
        self.assertTrue(success)
        
        job = self.finetuner.get_job_status(job_id)
        self.assertEqual(job.status, JobStatus.STOPPED)
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        model_id = "test-model-123"
        test_data = [{"prompt": "test", "completion": "result"}]
        
        result = self.finetuner.evaluate_model(model_id, test_data)
        
        self.assertIsInstance(result, EvaluationResult)
        self.assertEqual(result.model_id, model_id)
        self.assertGreater(result.accuracy, 0)
    
    def test_compare_models(self):
        """Test model comparison."""
        model_ids = ["model-a", "model-b"]
        
        results = self.finetuner.compare_models(model_ids)
        
        self.assertEqual(len(results), 2)
        self.assertIn("model-a", results)
        self.assertIn("model-b", results)
    
    def test_deploy_model(self):
        """Test model deployment."""
        model_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/test-model"
        endpoint_name = "test-endpoint"
        
        deployment_info = self.finetuner.deploy_model(model_arn, endpoint_name)
        
        self.assertEqual(deployment_info["endpoint_name"], endpoint_name)
        self.assertEqual(deployment_info["model_arn"], model_arn)
        self.assertEqual(deployment_info["status"], "deploying")
        self.assertEqual(deployment_info["traffic_percentage"], 100.0)
        self.assertIn("endpoint_url", deployment_info)
    
    def test_setup_ab_test(self):
        """Test A/B test setup."""
        model_a = "arn:aws:bedrock:us-east-1:123456789012:custom-model/model-a"
        model_b = "arn:aws:bedrock:us-east-1:123456789012:custom-model/model-b"
        
        ab_test = self.finetuner.setup_ab_test(model_a, model_b, (60.0, 40.0))
        
        self.assertIn("test_id", ab_test)
        self.assertEqual(ab_test["model_a"]["arn"], model_a)
        self.assertEqual(ab_test["model_b"]["arn"], model_b)
        self.assertEqual(ab_test["model_a"]["traffic_percentage"], 60.0)
        self.assertEqual(ab_test["model_b"]["traffic_percentage"], 40.0)
        self.assertEqual(ab_test["status"], "active")
    
    def test_setup_ab_test_invalid_split(self):
        """Test A/B test with invalid traffic split."""
        model_a = "arn:aws:bedrock:us-east-1:123456789012:custom-model/model-a"
        model_b = "arn:aws:bedrock:us-east-1:123456789012:custom-model/model-b"
        
        with self.assertRaises(ValueError):
            self.finetuner.setup_ab_test(model_a, model_b, (60.0, 50.0))  # Sum > 100
    
    def test_rollback_model(self):
        """Test model rollback."""
        current_model = "arn:aws:bedrock:us-east-1:123456789012:custom-model/current"
        previous_model = "arn:aws:bedrock:us-east-1:123456789012:custom-model/previous"
        
        rollback_info = self.finetuner.rollback_model(current_model, previous_model)
        
        self.assertIn("rollback_id", rollback_info)
        self.assertEqual(rollback_info["from_model"], current_model)
        self.assertEqual(rollback_info["to_model"], previous_model)
        self.assertEqual(rollback_info["status"], "in_progress")
    
    def test_get_cost_estimate(self):
        """Test comprehensive cost estimation."""
        cost_estimate = self.finetuner.get_cost_estimate(
            dataset_size=10000,
            epochs=3,
            expected_monthly_tokens=50000
        )
        
        self.assertIn("training", cost_estimate)
        self.assertIn("inference", cost_estimate)
        self.assertIn("total_first_year", cost_estimate)
        
        self.assertGreater(cost_estimate["total_first_year"], 0)
    
    def test_cleanup_resources(self):
        """Test resource cleanup."""
        # Create some old jobs
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://bucket/train.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        job_id = self.finetuner.create_training_job("old-job", config)
        
        # Manually set job as old and completed
        job = self.finetuner.active_jobs[job_id]
        job.created_at = datetime.now() - timedelta(days=35)
        job.status = JobStatus.COMPLETED
        
        cleanup_stats = self.finetuner.cleanup_resources(older_than_days=30)
        
        self.assertEqual(cleanup_stats["jobs_cleaned"], 1)
        self.assertNotIn(job_id, self.finetuner.active_jobs)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.finetuner = BedrockFineTuning(use_mock=True)
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_complete_finetuning_pipeline(self):
        """Test the complete finetuning pipeline end-to-end."""
        # 1. Prepare dataset
        sample_data = [
            {"prompt": "What is AI?", "completion": "Artificial Intelligence is..."},
            {"prompt": "Explain ML", "completion": "Machine Learning is..."},
            {"prompt": "Define NLP", "completion": "Natural Language Processing is..."}
        ]
        
        dataset_path = self.temp_dir / "training_data.jsonl"
        success, errors = self.finetuner.prepare_dataset(sample_data, dataset_path, "jsonl")
        self.assertTrue(success)
        
        # 2. Create training configuration
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://bucket/training_data.jsonl",
            output_s3_uri="s3://bucket/output/"
        )
        
        # 3. Get cost estimate
        cost_estimate = self.finetuner.get_cost_estimate(
            dataset_size=len(sample_data),
            epochs=config.hyperparameters["epochs"]
        )
        self.assertGreater(cost_estimate["total_first_year"], 0)
        
        # 4. Create training job
        job_id = self.finetuner.create_training_job("integration-test-job", config)
        self.assertIsNotNone(job_id)
        
        # 5. Monitor job status
        job = self.finetuner.get_job_status(job_id)
        self.assertIsNotNone(job)
        self.assertEqual(job.status, JobStatus.RUNNING)
        
        # 6. List all jobs
        jobs = self.finetuner.list_training_jobs()
        self.assertGreaterEqual(len(jobs), 1)
        
        # 7. Simulate job completion (mock client completes after 10 seconds)
        import time
        time.sleep(0.1)  # Small delay for testing
        
        # 8. Get final job status
        final_job = self.finetuner.get_job_status(job_id)
        self.assertIsNotNone(final_job)
        
        print(f"Integration test completed successfully!")
        print(f"- Dataset prepared: {dataset_path}")
        print(f"- Training job created: {job_id}")
        print(f"- Estimated cost: ${cost_estimate['total_first_year']:.2f}")
        print(f"- Final job status: {final_job.status.value}")


def run_all_tests():
    """Run all tests and display results."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestDatasetValidator,
        TestHyperparameterOptimizer,
        TestModelEvaluator,
        TestCostEstimator,
        TestTrainingConfig,
        TestBedrockFineTuning,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"TEST SUMMARY")
    print(f"{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    if result.failures:
        print(f"\nFAILURES:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print(f"\nERRORS:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)