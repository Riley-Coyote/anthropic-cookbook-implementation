"""
AWS Bedrock Finetuning Pipeline - Examples
==========================================

This file contains comprehensive examples demonstrating all features
of the AWS Bedrock finetuning pipeline implementation.
"""

import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from aws_bedrock_finetuning import (
    BedrockFineTuning,
    DatasetValidator,
    HyperparameterOptimizer,
    ModelEvaluator,
    CostEstimator,
    TrainingConfig,
    ModelType
)


def example_1_basic_finetuning():
    """Example 1: Basic finetuning workflow."""
    print("=" * 60)
    print("EXAMPLE 1: Basic Finetuning Workflow")
    print("=" * 60)
    
    # Initialize the finetuning pipeline with mock client
    finetuner = BedrockFineTuning(use_mock=True)
    
    # Sample training data for a customer service chatbot
    training_data = [
        {
            "prompt": "How do I return an item?",
            "completion": "To return an item, please visit our returns portal at example.com/returns or contact customer service. You have 30 days from purchase to return most items."
        },
        {
            "prompt": "What is your shipping policy?",
            "completion": "We offer free standard shipping on orders over $50. Standard shipping takes 3-5 business days. Express shipping is available for an additional fee."
        },
        {
            "prompt": "How can I track my order?",
            "completion": "You can track your order using the tracking number sent to your email, or by logging into your account on our website and viewing your order history."
        },
        {
            "prompt": "What payment methods do you accept?",
            "completion": "We accept all major credit cards (Visa, MasterCard, American Express), PayPal, Apple Pay, and Google Pay for your convenience."
        },
        {
            "prompt": "How do I cancel my order?",
            "completion": "Orders can be cancelled within 1 hour of placement by logging into your account or contacting customer service immediately."
        }
    ]
    
    # Create temporary directory for this example
    temp_dir = Path(tempfile.mkdtemp())
    
    try:
        # Step 1: Prepare dataset
        print("\n1. Preparing dataset...")
        dataset_path = temp_dir / "customer_service_training.jsonl"
        success, errors = finetuner.prepare_dataset(training_data, dataset_path, "jsonl")
        
        if success:
            print(f"✅ Dataset prepared successfully: {dataset_path}")
        else:
            print(f"❌ Dataset preparation failed: {errors}")
            return
        
        # Step 2: Create training configuration
        print("\n2. Creating training configuration...")
        config = TrainingConfig(
            model_name=ModelType.CLAUDE_3_HAIKU.value,
            training_data_s3_uri="s3://my-company-bucket/customer_service_training.jsonl",
            output_s3_uri="s3://my-company-bucket/output/customer-service-model/",
            hyperparameters={
                "learning_rate": 0.0001,
                "batch_size": 8,
                "epochs": 3
            },
            tags={"project": "customer-service", "env": "production"}
        )
        print(f"✅ Configuration created for model: {config.model_name}")
        
        # Step 3: Get cost estimate
        print("\n3. Getting cost estimate...")
        cost_estimate = finetuner.get_cost_estimate(
            dataset_size=len(training_data),
            epochs=config.hyperparameters["epochs"],
            expected_monthly_tokens=25000
        )
        
        print(f"💰 Cost Breakdown:")
        print(f"   - Training: ${cost_estimate['training']['total_cost_usd']:.2f}")
        print(f"   - Monthly inference: ${cost_estimate['inference']['monthly_cost_usd']:.2f}")
        print(f"   - First year total: ${cost_estimate['total_first_year']:.2f}")
        
        # Step 4: Create training job
        print("\n4. Creating training job...")
        job_id = finetuner.create_training_job(
            job_name="customer-service-bot-v1",
            config=config,
            optimize_hyperparameters=False  # Keep original hyperparameters
        )
        print(f"✅ Training job created: {job_id}")
        
        # Step 5: Monitor progress
        print("\n5. Monitoring training progress...")
        for i in range(3):
            job = finetuner.get_job_status(job_id)
            if job:
                print(f"   Status: {job.status.value}, Progress: {job.training_progress:.1f}%")
                if job.metrics:
                    print(f"   Metrics: Loss={job.metrics.get('loss', 'N/A'):.3f}, "
                          f"Accuracy={job.metrics.get('accuracy', 'N/A'):.3f}")
                
                if job.status.value == "completed":
                    print(f"🎉 Training completed! Model ARN: {job.custom_model_arn}")
                    break
            time.sleep(1)  # Wait between status checks
        
        print("\n✅ Basic finetuning workflow completed!")
        
    finally:
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def example_2_hyperparameter_optimization():
    """Example 2: Advanced hyperparameter optimization."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Hyperparameter Optimization")
    print("=" * 60)
    
    # Initialize components
    finetuner = BedrockFineTuning(use_mock=True)
    optimizer = HyperparameterOptimizer()
    
    # Base configuration
    base_config = {
        "learning_rate": 0.0001,
        "batch_size": 8,
        "epochs": 3,
        "warmup_steps": 100,
        "weight_decay": 0.01
    }
    
    print("\n1. Original hyperparameters:")
    for key, value in base_config.items():
        print(f"   {key}: {value}")
    
    # Random search optimization
    print("\n2. Random search optimization:")
    for i in range(3):
        optimized = optimizer.suggest_hyperparameters(base_config, "random")
        print(f"   Suggestion {i+1}:")
        for key, value in optimized.items():
            if key in base_config:
                change = "↑" if value > base_config[key] else "↓" if value < base_config[key] else "="
                print(f"     {key}: {value} {change}")
    
    # Grid search optimization
    print("\n3. Grid search optimization:")
    for i in range(5):
        grid_optimized = optimizer.suggest_hyperparameters(base_config, "grid")
        print(f"   Grid combination {i+1}:")
        print(f"     learning_rate: {grid_optimized['learning_rate']}")
        print(f"     batch_size: {grid_optimized['batch_size']}")
        print(f"     epochs: {grid_optimized['epochs']}")
        
        # Simulate trying this combination
        optimizer.optimization_history.append(grid_optimized)
    
    # Create training job with optimization
    print("\n4. Creating training job with automatic optimization...")
    
    config = TrainingConfig(
        model_name=ModelType.CLAUDE_3_SONNET.value,
        training_data_s3_uri="s3://my-bucket/optimized_training.jsonl",
        output_s3_uri="s3://my-bucket/output/optimized-model/",
        hyperparameters=base_config
    )
    
    job_id = finetuner.create_training_job(
        job_name="optimized-model-v1",
        config=config,
        optimize_hyperparameters=True  # Enable optimization
    )
    
    # Check what hyperparameters were selected
    job = finetuner.get_job_status(job_id)
    if job:
        print(f"✅ Job created with optimized hyperparameters:")
        for key, value in job.config.hyperparameters.items():
            if key in base_config:
                change = "↑" if value > base_config[key] else "↓" if value < base_config[key] else "="
                print(f"   {key}: {value} {change}")
    
    print("\n✅ Hyperparameter optimization example completed!")


def example_3_model_evaluation_and_comparison():
    """Example 3: Model evaluation and comparison."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Model Evaluation and Comparison")
    print("=" * 60)
    
    # Initialize evaluator
    finetuner = BedrockFineTuning(use_mock=True)
    
    # Sample test data for evaluation
    test_data = [
        {"prompt": "What is artificial intelligence?", "completion": "AI is the simulation of human intelligence..."},
        {"prompt": "How does machine learning work?", "completion": "Machine learning algorithms learn patterns..."},
        {"prompt": "Explain deep learning", "completion": "Deep learning uses neural networks with multiple layers..."},
    ]
    
    print(f"\n1. Evaluating models on {len(test_data)} test examples...")
    
    # Create some mock model IDs
    model_ids = [
        "claude-3-haiku-finetuned-v1",
        "claude-3-haiku-finetuned-v2",
        "claude-3-sonnet-finetuned-v1"
    ]
    
    # Evaluate individual models
    print("\n2. Individual model evaluations:")
    individual_results = {}
    for model_id in model_ids:
        result = finetuner.evaluate_model(model_id, test_data)
        individual_results[model_id] = result
        
        print(f"\n   📊 {model_id}:")
        print(f"     Accuracy: {result.accuracy:.3f}")
        print(f"     Perplexity: {result.perplexity:.2f}")
        print(f"     BLEU Score: {result.bleu_score:.3f}")
        print(f"     ROUGE-1: {result.rouge_scores['rouge-1']:.3f}")
        print(f"     ROUGE-2: {result.rouge_scores['rouge-2']:.3f}")
        print(f"     ROUGE-L: {result.rouge_scores['rouge-l']:.3f}")
    
    # Compare all models at once
    print("\n3. Comparative analysis:")
    comparison_results = finetuner.compare_models(model_ids)
    
    # Find best performing model
    best_model = max(comparison_results.items(), key=lambda x: x[1].accuracy)
    best_bleu = max(comparison_results.items(), key=lambda x: x[1].bleu_score)
    
    print(f"\n   🏆 Best accuracy: {best_model[0]} ({best_model[1].accuracy:.3f})")
    print(f"   🏆 Best BLEU score: {best_bleu[0]} ({best_bleu[1].bleu_score:.3f})")
    
    # Performance ranking
    print("\n4. Performance ranking by accuracy:")
    sorted_models = sorted(comparison_results.items(), key=lambda x: x[1].accuracy, reverse=True)
    for i, (model_id, result) in enumerate(sorted_models, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
        print(f"   {medal} {model_id}: {result.accuracy:.3f}")
    
    print("\n✅ Model evaluation and comparison completed!")


def example_4_ab_testing_and_deployment():
    """Example 4: A/B testing and deployment workflow."""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: A/B Testing and Deployment")
    print("=" * 60)
    
    finetuner = BedrockFineTuning(use_mock=True)
    
    # Simulate having two trained models
    model_a_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/customer-service-v1"
    model_b_arn = "arn:aws:bedrock:us-east-1:123456789012:custom-model/customer-service-v2"
    
    print(f"\n1. Models ready for deployment:")
    print(f"   Model A: {model_a_arn}")
    print(f"   Model B: {model_b_arn}")
    
    # Evaluate both models first
    print(f"\n2. Pre-deployment evaluation:")
    test_data = [{"prompt": "test", "completion": "response"}]
    
    eval_a = finetuner.evaluate_model(model_a_arn, test_data)
    eval_b = finetuner.evaluate_model(model_b_arn, test_data)
    
    print(f"   Model A - Accuracy: {eval_a.accuracy:.3f}, BLEU: {eval_a.bleu_score:.3f}")
    print(f"   Model B - Accuracy: {eval_b.accuracy:.3f}, BLEU: {eval_b.bleu_score:.3f}")
    
    # Set up A/B test
    print(f"\n3. Setting up A/B test (70/30 split):")
    ab_test = finetuner.setup_ab_test(
        model_a_arn=model_a_arn,
        model_b_arn=model_b_arn,
        traffic_split=(70.0, 30.0)
    )
    
    print(f"   ✅ A/B Test ID: {ab_test['test_id']}")
    print(f"   📊 Traffic Split:")
    print(f"     Model A: {ab_test['model_a']['traffic_percentage']}%")
    print(f"     Model B: {ab_test['model_b']['traffic_percentage']}%")
    print(f"   📅 Started: {ab_test['created_at']}")
    
    # Deploy Model A to production first
    print(f"\n4. Deploying Model A to production endpoint:")
    deployment_a = finetuner.deploy_model(
        model_arn=model_a_arn,
        endpoint_name="customer-service-production",
        traffic_percentage=70.0
    )
    
    print(f"   ✅ Deployment Status: {deployment_a['status']}")
    print(f"   🔗 Endpoint URL: {deployment_a['endpoint_url']}")
    print(f"   📊 Traffic: {deployment_a['traffic_percentage']}%")
    
    # Deploy Model B to the same endpoint for A/B testing
    print(f"\n5. Deploying Model B for A/B testing:")
    deployment_b = finetuner.deploy_model(
        model_arn=model_b_arn,
        endpoint_name="customer-service-production-b",
        traffic_percentage=30.0
    )
    
    print(f"   ✅ Deployment Status: {deployment_b['status']}")
    print(f"   📊 Traffic: {deployment_b['traffic_percentage']}%")
    
    # Simulate A/B test results and decision
    print(f"\n6. Simulating A/B test results (after 1 week):")
    
    # Mock metrics (in reality, these would come from your monitoring system)
    metrics_a = {
        "response_time_ms": 150,
        "user_satisfaction": 4.2,
        "task_completion_rate": 0.87,
        "error_rate": 0.02
    }
    
    metrics_b = {
        "response_time_ms": 140,
        "user_satisfaction": 4.5,
        "task_completion_rate": 0.91,
        "error_rate": 0.015
    }
    
    print(f"   Model A Metrics:")
    for metric, value in metrics_a.items():
        print(f"     {metric}: {value}")
    
    print(f"   Model B Metrics:")
    for metric, value in metrics_b.items():
        print(f"     {metric}: {value}")
    
    # Decision: Model B performs better
    print(f"\n7. A/B test results: Model B wins! 🎉")
    print(f"   Model B shows:")
    print(f"   - 6.7% faster response time")
    print(f"   - 7.1% higher user satisfaction")
    print(f"   - 4.6% better task completion")
    print(f"   - 25% lower error rate")
    
    # Full deployment of Model B
    print(f"\n8. Deploying Model B to 100% traffic:")
    final_deployment = finetuner.deploy_model(
        model_arn=model_b_arn,
        endpoint_name="customer-service-production",
        traffic_percentage=100.0
    )
    
    print(f"   ✅ Model B now serving 100% of traffic")
    print(f"   🔗 Production endpoint: {final_deployment['endpoint_url']}")
    
    print("\n✅ A/B testing and deployment workflow completed!")


def example_5_dataset_preparation_and_formats():
    """Example 5: Advanced dataset preparation and format handling."""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Dataset Preparation and Format Handling")
    print("=" * 60)
    
    validator = DatasetValidator()
    temp_dir = Path(tempfile.mkdtemp())
    
    try:
        # Create sample data in different formats
        print("\n1. Creating sample datasets in different formats:")
        
        # 1. List of dictionaries
        list_data = [
            {"prompt": "What is Python?", "completion": "Python is a programming language..."},
            {"prompt": "Explain variables", "completion": "Variables store data values..."},
            {"prompt": "What are functions?", "completion": "Functions are reusable blocks of code..."}
        ]
        
        # 2. Pandas DataFrame
        df_data = pd.DataFrame([
            {"prompt": "What is a loop?", "completion": "A loop repeats code execution..."},
            {"prompt": "Define recursion", "completion": "Recursion is when a function calls itself..."},
            {"prompt": "Explain OOP", "completion": "Object-Oriented Programming organizes code..."}
        ])
        
        # 3. CSV file
        csv_path = temp_dir / "training_data.csv"
        csv_data = pd.DataFrame([
            {"prompt": "What is debugging?", "completion": "Debugging is finding and fixing errors..."},
            {"prompt": "What are APIs?", "completion": "APIs allow different software to communicate..."}
        ])
        csv_data.to_csv(csv_path, index=False)
        
        print(f"   ✅ Created list data: {len(list_data)} examples")
        print(f"   ✅ Created DataFrame: {len(df_data)} examples") 
        print(f"   ✅ Created CSV file: {csv_path}")
        
        # Convert to different formats
        print(f"\n2. Converting data to JSONL format:")
        
        # Convert list to JSONL
        jsonl_from_list = temp_dir / "from_list.jsonl"
        success = validator.convert_to_jsonl(list_data, jsonl_from_list)
        print(f"   List → JSONL: {'✅' if success else '❌'}")
        
        # Convert DataFrame to JSONL
        jsonl_from_df = temp_dir / "from_dataframe.jsonl"
        success = validator.convert_to_jsonl(df_data, jsonl_from_df)
        print(f"   DataFrame → JSONL: {'✅' if success else '❌'}")
        
        # Convert CSV to JSONL (via file path)
        jsonl_from_csv = temp_dir / "from_csv.jsonl"
        finetuner = BedrockFineTuning(use_mock=True)
        success, errors = finetuner.prepare_dataset(str(csv_path), jsonl_from_csv, "jsonl")
        print(f"   CSV → JSONL: {'✅' if success else '❌'}")
        
        # Convert to Parquet format
        print(f"\n3. Converting data to Parquet format:")
        
        parquet_from_list = temp_dir / "from_list.parquet"
        success = validator.convert_to_parquet(list_data, parquet_from_list)
        print(f"   List → Parquet: {'✅' if success else '❌'}")
        
        parquet_from_df = temp_dir / "from_dataframe.parquet"
        success = validator.convert_to_parquet(df_data, parquet_from_df)
        print(f"   DataFrame → Parquet: {'✅' if success else '❌'}")
        
        # Validate JSONL files
        print(f"\n4. Validating JSONL format:")
        
        jsonl_files = [jsonl_from_list, jsonl_from_df, jsonl_from_csv]
        for i, jsonl_file in enumerate(jsonl_files, 1):
            if jsonl_file.exists():
                is_valid, errors = validator.validate_jsonl_format(jsonl_file)
                status = "✅ Valid" if is_valid else f"❌ Invalid ({len(errors)} errors)"
                print(f"   File {i}: {status}")
                if errors:
                    for error in errors[:3]:  # Show first 3 errors
                        print(f"     - {error}")
        
        # Create invalid JSONL for demonstration
        print(f"\n5. Demonstrating validation error detection:")
        
        invalid_jsonl = temp_dir / "invalid.jsonl"
        with open(invalid_jsonl, 'w') as f:
            f.write('{"prompt": "Valid line"}\n')  # Missing completion
            f.write('invalid json line\n')        # Invalid JSON
            f.write('{"completion": "No prompt"}\n')  # Missing prompt
        
        is_valid, errors = validator.validate_jsonl_format(invalid_jsonl)
        print(f"   Invalid file validation: {'✅ Valid' if is_valid else f'❌ Invalid ({len(errors)} errors)'}")
        for error in errors:
            print(f"     - {error}")
        
        # Show file sizes and statistics
        print(f"\n6. File statistics:")
        for file_path in [jsonl_from_list, jsonl_from_df, jsonl_from_csv, parquet_from_list, parquet_from_df]:
            if file_path.exists():
                size_bytes = file_path.stat().st_size
                print(f"   {file_path.name}: {size_bytes} bytes")
        
        print("\n✅ Dataset preparation and format handling completed!")
        
    finally:
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def example_6_cost_optimization_and_monitoring():
    """Example 6: Cost optimization and resource monitoring."""
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Cost Optimization and Resource Monitoring")
    print("=" * 60)
    
    finetuner = BedrockFineTuning(use_mock=True)
    cost_estimator = CostEstimator()
    
    # Different scenarios for cost analysis
    scenarios = [
        {"name": "Small Project", "dataset_size": 1000, "epochs": 2, "monthly_tokens": 10000},
        {"name": "Medium Project", "dataset_size": 10000, "epochs": 3, "monthly_tokens": 50000},
        {"name": "Large Project", "dataset_size": 50000, "epochs": 4, "monthly_tokens": 200000},
        {"name": "Enterprise Project", "dataset_size": 100000, "epochs": 5, "monthly_tokens": 500000}
    ]
    
    print("\n1. Cost analysis for different project sizes:")
    print("   " + "-" * 80)
    print("   | Project Type      | Training | Monthly  | Yearly   | Total 1st Year |")
    print("   " + "-" * 80)
    
    for scenario in scenarios:
        cost_estimate = cost_estimator.estimate_training_cost(
            scenario["dataset_size"], scenario["epochs"]
        )
        inference_cost = cost_estimator.estimate_inference_cost(
            scenario["monthly_tokens"]
        )
        total_first_year = cost_estimate["total_cost_usd"] + inference_cost["yearly_cost_usd"]
        
        print(f"   | {scenario['name']:<17} | ${cost_estimate['total_cost_usd']:>6.2f}   | "
              f"${inference_cost['monthly_cost_usd']:>6.2f}   | ${inference_cost['yearly_cost_usd']:>6.2f}   | "
              f"${total_first_year:>12.2f}   |")
    
    print("   " + "-" * 80)
    
    # Cost optimization strategies
    print("\n2. Cost optimization strategies:")
    
    base_scenario = {"dataset_size": 10000, "epochs": 3, "monthly_tokens": 50000}
    base_cost = finetuner.get_cost_estimate(**base_scenario)
    
    optimizations = [
        {"name": "Reduce epochs", "dataset_size": 10000, "epochs": 2, "monthly_tokens": 50000},
        {"name": "Smaller dataset", "dataset_size": 5000, "epochs": 3, "monthly_tokens": 50000},
        {"name": "Lower usage", "dataset_size": 10000, "epochs": 3, "monthly_tokens": 25000},
        {"name": "All optimizations", "dataset_size": 5000, "epochs": 2, "monthly_tokens": 25000}
    ]
    
    print(f"   Baseline cost: ${base_cost['total_first_year']:.2f}")
    
    for opt in optimizations:
        opt_cost = finetuner.get_cost_estimate(**opt)
        savings = base_cost['total_first_year'] - opt_cost['total_first_year']
        savings_pct = (savings / base_cost['total_first_year']) * 100
        
        print(f"   {opt['name']:<20}: ${opt_cost['total_first_year']:>8.2f} "
              f"(saves ${savings:>6.2f}, {savings_pct:>4.1f}%)")
    
    # Create training jobs for monitoring
    print("\n3. Creating training jobs for monitoring:")
    
    job_configs = [
        {"name": "development-model", "model": ModelType.CLAUDE_3_HAIKU.value},
        {"name": "staging-model", "model": ModelType.CLAUDE_3_SONNET.value},
        {"name": "production-model", "model": ModelType.CLAUDE_3_OPUS.value}
    ]
    
    created_jobs = []
    for job_config in job_configs:
        config = TrainingConfig(
            model_name=job_config["model"],
            training_data_s3_uri=f"s3://my-bucket/{job_config['name']}-data.jsonl",
            output_s3_uri=f"s3://my-bucket/output/{job_config['name']}/"
        )
        
        job_id = finetuner.create_training_job(job_config["name"], config)
        created_jobs.append(job_id)
        print(f"   ✅ Created job: {job_config['name']} ({job_id})")
    
    # Monitor resource usage
    print("\n4. Monitoring resource usage:")
    
    total_estimated_cost = 0
    active_jobs = finetuner.list_training_jobs()
    
    print(f"   Active training jobs: {len(active_jobs)}")
    for job in active_jobs:
        print(f"   📊 {job.job_name}:")
        print(f"     Status: {job.status.value}")
        print(f"     Progress: {job.training_progress:.1f}%")
        print(f"     Estimated cost: ${job.cost_estimate:.2f}")
        print(f"     Model: {job.model_name}")
        total_estimated_cost += job.cost_estimate
    
    print(f"\n   💰 Total estimated cost for active jobs: ${total_estimated_cost:.2f}")
    
    # Resource cleanup demonstration
    print("\n5. Resource cleanup for cost management:")
    
    # Simulate some old completed jobs
    for job_id in created_jobs[:2]:  # Mark first two as old and completed
        job = finetuner.active_jobs[job_id]
        job.status = finetuner.active_jobs[job_id].status.__class__.COMPLETED
        job.created_at = datetime.now() - pd.Timedelta(days=35)
    
    cleanup_stats = finetuner.cleanup_resources(older_than_days=30)
    print(f"   🧹 Cleanup results:")
    print(f"     Jobs cleaned: {cleanup_stats['jobs_cleaned']}")
    print(f"     Models cleaned: {cleanup_stats['models_cleaned']}")
    
    # Cost tracking over time
    print("\n6. Cost tracking recommendations:")
    cost_tracking_tips = [
        "Set up CloudWatch alarms for training job costs",
        "Monitor inference token usage daily",
        "Regular cleanup of old resources (monthly)",
        "Use smaller datasets for experimentation",
        "Implement cost budgets and alerts",
        "Track ROI metrics for each model"
    ]
    
    for i, tip in enumerate(cost_tracking_tips, 1):
        print(f"   {i}. {tip}")
    
    print("\n✅ Cost optimization and monitoring example completed!")


def example_7_production_deployment_pipeline():
    """Example 7: Complete production deployment pipeline."""
    print("\n" + "=" * 60)
    print("EXAMPLE 7: Production Deployment Pipeline")
    print("=" * 60)
    
    finetuner = BedrockFineTuning(use_mock=True)
    
    # Simulate a complete production pipeline
    print("\n🚀 Production Deployment Pipeline")
    
    # Step 1: Model Development
    print("\n1. Model Development Phase")
    dev_config = TrainingConfig(
        model_name=ModelType.CLAUDE_3_HAIKU.value,
        training_data_s3_uri="s3://company-bucket/dev/training-v1.jsonl",
        validation_data_s3_uri="s3://company-bucket/dev/validation-v1.jsonl",
        output_s3_uri="s3://company-bucket/models/dev/",
        tags={"env": "development", "version": "1.0", "team": "ai-team"}
    )
    
    dev_job_id = finetuner.create_training_job("development-model-v1", dev_config)
    print(f"   ✅ Development model training started: {dev_job_id}")
    
    # Step 2: Quality Gate - Evaluation
    print("\n2. Quality Gate - Model Evaluation")
    
    # Simulate completed development model
    dev_model_arn = f"arn:aws:bedrock:us-east-1:123456789012:custom-model/{dev_job_id}"
    test_data = [{"prompt": "test", "completion": "response"}]
    
    dev_evaluation = finetuner.evaluate_model(dev_model_arn, test_data)
    print(f"   📊 Development Model Metrics:")
    print(f"     Accuracy: {dev_evaluation.accuracy:.3f}")
    print(f"     BLEU Score: {dev_evaluation.bleu_score:.3f}")
    print(f"     Perplexity: {dev_evaluation.perplexity:.2f}")
    
    # Quality gate thresholds
    quality_gates = {
        "min_accuracy": 0.80,
        "max_perplexity": 5.0,
        "min_bleu": 0.65
    }
    
    passes_quality_gate = (
        dev_evaluation.accuracy >= quality_gates["min_accuracy"] and
        dev_evaluation.perplexity <= quality_gates["max_perplexity"] and
        dev_evaluation.bleu_score >= quality_gates["min_bleu"]
    )
    
    if passes_quality_gate:
        print(f"   ✅ Model passes quality gate!")
    else:
        print(f"   ❌ Model fails quality gate - stopping deployment")
        return
    
    # Step 3: Staging Deployment
    print("\n3. Staging Deployment")
    
    staging_deployment = finetuner.deploy_model(
        model_arn=dev_model_arn,
        endpoint_name="staging-endpoint-v1",
        traffic_percentage=100.0
    )
    
    print(f"   ✅ Model deployed to staging: {staging_deployment['endpoint_name']}")
    print(f"   🔗 Staging URL: {staging_deployment['endpoint_url']}")
    
    # Step 4: Staging Tests
    print("\n4. Staging Integration Tests")
    
    # Simulate integration tests
    staging_tests = [
        {"name": "Response time test", "status": "passed", "value": "145ms"},
        {"name": "Load test", "status": "passed", "value": "100 req/s"},
        {"name": "Integration test", "status": "passed", "value": "98% success"},
        {"name": "Security scan", "status": "passed", "value": "No issues"}
    ]
    
    all_tests_passed = all(test["status"] == "passed" for test in staging_tests)
    
    print(f"   🧪 Integration Test Results:")
    for test in staging_tests:
        status_icon = "✅" if test["status"] == "passed" else "❌"
        print(f"     {status_icon} {test['name']}: {test['value']}")
    
    if not all_tests_passed:
        print(f"   ❌ Staging tests failed - stopping deployment")
        return
    
    print(f"   ✅ All staging tests passed!")
    
    # Step 5: Production Deployment with Blue-Green Strategy
    print("\n5. Production Deployment (Blue-Green Strategy)")
    
    # Current production model (Blue)
    current_prod_model = "arn:aws:bedrock:us-east-1:123456789012:custom-model/production-v0"
    
    print(f"   Current production (Blue): {current_prod_model}")
    print(f"   New model (Green): {dev_model_arn}")
    
    # Deploy new model to green environment
    green_deployment = finetuner.deploy_model(
        model_arn=dev_model_arn,
        endpoint_name="production-green-v1",
        traffic_percentage=0.0  # Start with 0% traffic
    )
    
    print(f"   ✅ Green deployment ready: {green_deployment['endpoint_name']}")
    
    # Step 6: Canary Deployment (5% traffic)
    print("\n6. Canary Deployment (5% traffic)")
    
    ab_test = finetuner.setup_ab_test(
        model_a_arn=current_prod_model,  # Blue - 95%
        model_b_arn=dev_model_arn,       # Green - 5%
        traffic_split=(95.0, 5.0)
    )
    
    print(f"   ✅ Canary deployment active: {ab_test['test_id']}")
    print(f"   📊 Traffic split: 95% blue, 5% green")
    
    # Monitor canary metrics (simulated)
    print(f"\n   📈 Canary Metrics (30 minutes):")
    canary_metrics = {
        "error_rate": 0.01,
        "avg_response_time": 142,
        "user_satisfaction": 4.6,
        "conversion_rate": 0.23
    }
    
    baseline_metrics = {
        "error_rate": 0.015,
        "avg_response_time": 150,
        "user_satisfaction": 4.4,
        "conversion_rate": 0.22
    }
    
    print(f"     Green model: Error={canary_metrics['error_rate']:.1%}, "
          f"RT={canary_metrics['avg_response_time']}ms, "
          f"Satisfaction={canary_metrics['user_satisfaction']:.1f}")
    print(f"     Blue model:  Error={baseline_metrics['error_rate']:.1%}, "
          f"RT={baseline_metrics['avg_response_time']}ms, "
          f"Satisfaction={baseline_metrics['user_satisfaction']:.1f}")
    
    # Canary success criteria
    canary_success = (
        canary_metrics["error_rate"] <= baseline_metrics["error_rate"] * 1.1 and  # Within 10%
        canary_metrics["avg_response_time"] <= baseline_metrics["avg_response_time"] * 1.1 and
        canary_metrics["user_satisfaction"] >= baseline_metrics["user_satisfaction"] * 0.95
    )
    
    if canary_success:
        print(f"   ✅ Canary metrics are healthy!")
    else:
        print(f"   ❌ Canary metrics show issues - triggering rollback")
        rollback_info = finetuner.rollback_model(dev_model_arn, current_prod_model)
        print(f"   🔄 Rollback initiated: {rollback_info['rollback_id']}")
        return
    
    # Step 7: Gradual Traffic Increase
    print("\n7. Gradual Traffic Increase")
    
    traffic_increases = [20.0, 50.0, 100.0]
    
    for target_traffic in traffic_increases:
        remaining_traffic = 100.0 - target_traffic
        
        print(f"   📈 Increasing green traffic to {target_traffic}% (blue: {remaining_traffic}%)")
        
        # Update A/B test
        updated_ab_test = finetuner.setup_ab_test(
            model_a_arn=current_prod_model,
            model_b_arn=dev_model_arn,
            traffic_split=(remaining_traffic, target_traffic)
        )
        
        # Monitor for a period (simulated)
        print(f"     ⏱️  Monitoring for stability...")
        
        # Simulate successful monitoring
        if target_traffic == 100.0:
            print(f"   ✅ Full traffic migration completed!")
        else:
            print(f"     ✅ Traffic increase successful, continuing...")
    
    # Step 8: Final Production Deployment
    print("\n8. Final Production Status")
    
    final_deployment = finetuner.deploy_model(
        model_arn=dev_model_arn,
        endpoint_name="production-primary",
        traffic_percentage=100.0
    )
    
    print(f"   ✅ New model is now serving 100% of production traffic")
    print(f"   🔗 Production endpoint: {final_deployment['endpoint_url']}")
    print(f"   📅 Deployment completed: {final_deployment['deployed_at']}")
    
    # Step 9: Post-Deployment Monitoring
    print("\n9. Post-Deployment Monitoring Setup")
    
    monitoring_setup = [
        "CloudWatch alarms configured",
        "Error rate monitoring active", 
        "Performance dashboards updated",
        "Business metrics tracking enabled",
        "Rollback procedures documented"
    ]
    
    for item in monitoring_setup:
        print(f"   ✅ {item}")
    
    # Step 10: Model Version Management
    print("\n10. Model Version Management")
    
    version_info = {
        "current_production": dev_model_arn,
        "previous_version": current_prod_model,
        "deployment_date": datetime.now().isoformat(),
        "rollback_available": True,
        "performance_baseline": {
            "accuracy": dev_evaluation.accuracy,
            "latency_p95": 180,
            "error_rate": 0.01
        }
    }
    
    print(f"   📋 Version Registry Updated:")
    print(f"     Current: {version_info['current_production']}")
    print(f"     Previous: {version_info['previous_version']}")
    print(f"     Deployed: {version_info['deployment_date']}")
    print(f"     Rollback ready: {'✅' if version_info['rollback_available'] else '❌'}")
    
    print(f"\n🎉 Production deployment pipeline completed successfully!")
    print(f"   Total deployment time: ~2 hours (automated)")
    print(f"   Zero-downtime deployment achieved")
    print(f"   Model performance verified at each stage")
    print(f"   Rollback capability maintained")


def run_all_examples():
    """Run all examples in sequence."""
    examples = [
        example_1_basic_finetuning,
        example_2_hyperparameter_optimization,
        example_3_model_evaluation_and_comparison,
        example_4_ab_testing_and_deployment,
        example_5_dataset_preparation_and_formats,
        example_6_cost_optimization_and_monitoring,
        example_7_production_deployment_pipeline
    ]
    
    print("🚀 AWS Bedrock Finetuning Pipeline - Comprehensive Examples")
    print("=" * 80)
    
    for i, example_func in enumerate(examples, 1):
        try:
            print(f"\n{'🎯' * 3} Running Example {i}/{len(examples)} {'🎯' * 3}")
            example_func()
            time.sleep(1)  # Brief pause between examples
        except Exception as e:
            print(f"❌ Example {i} failed: {str(e)}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("✅ All examples completed!")
    print("🎓 You've seen the full capabilities of the AWS Bedrock Finetuning Pipeline")
    print("📚 Check the README.md for detailed documentation")
    print("🧪 Run the test suite with: python test_aws_bedrock_finetuning.py")


if __name__ == "__main__":
    # You can run individual examples or all at once
    import sys
    
    if len(sys.argv) > 1:
        example_num = int(sys.argv[1])
        examples = [
            example_1_basic_finetuning,
            example_2_hyperparameter_optimization,
            example_3_model_evaluation_and_comparison,
            example_4_ab_testing_and_deployment,
            example_5_dataset_preparation_and_formats,
            example_6_cost_optimization_and_monitoring,
            example_7_production_deployment_pipeline
        ]
        
        if 1 <= example_num <= len(examples):
            print(f"Running Example {example_num}...")
            examples[example_num - 1]()
        else:
            print(f"Invalid example number. Choose between 1-{len(examples)}")
    else:
        # Run all examples
        run_all_examples()