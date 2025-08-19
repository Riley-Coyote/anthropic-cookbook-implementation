"""
Evaluation framework for classification models.

This module provides comprehensive evaluation capabilities including
confusion matrices, classification reports, and visualization tools.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import concurrent.futures
import logging
from typing import List, Dict, Any, Callable, Optional, Tuple
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

logger = logging.getLogger(__name__)


class ClassificationEvaluator:
    """
    Comprehensive evaluation framework for classification models.
    """
    
    def __init__(self, max_concurrent_requests: int = 1):
        """
        Initialize evaluator.
        
        Args:
            max_concurrent_requests: Maximum concurrent API requests for evaluation.
        """
        self.max_concurrent_requests = max_concurrent_requests
    
    def evaluate(self, 
                 X: List[str], 
                 y_true: List[str], 
                 classifier_func: Callable[[str], str],
                 batch_size: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate a classifier on test data.
        
        Args:
            X: List of input texts.
            y_true: List of true labels.
            classifier_func: Classification function that takes text and returns label.
            batch_size: Batch size for concurrent processing. Uses max_concurrent_requests if None.
            
        Returns:
            Dictionary containing evaluation metrics and predictions.
        """
        if batch_size is None:
            batch_size = self.max_concurrent_requests
            
        logger.info(f"Evaluating classifier on {len(X)} samples with batch size {batch_size}")
        
        y_pred = []
        
        # Use ThreadPoolExecutor for concurrent classification
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
            # Submit classification tasks in batches
            futures = []
            for i in range(0, len(X), batch_size):
                batch_X = X[i:i+batch_size]
                batch_futures = [executor.submit(classifier_func, text) for text in batch_X]
                futures.extend(batch_futures)
            
            # Collect results in order
            for i, future in enumerate(futures):
                try:
                    predicted_label = future.result()
                    y_pred.append(predicted_label)
                except Exception as e:
                    logger.error(f"Error classifying sample {i}: {e}")
                    y_pred.append("General Inquiries")  # Default fallback
        
        # Normalize labels (remove extra whitespace)
        y_true_normalized = [label.strip() for label in y_true]
        y_pred_normalized = [label.strip() for label in y_pred]
        
        # Calculate metrics
        accuracy = accuracy_score(y_true_normalized, y_pred_normalized)
        f1_macro = f1_score(y_true_normalized, y_pred_normalized, average='macro')
        f1_weighted = f1_score(y_true_normalized, y_pred_normalized, average='weighted')
        
        # Get unique labels for classification report
        labels = sorted(list(set(y_true_normalized + y_pred_normalized)))
        
        # Generate classification report
        report = classification_report(
            y_true_normalized, 
            y_pred_normalized, 
            labels=labels,
            zero_division=0,
            output_dict=True
        )
        
        # Generate confusion matrix
        cm = confusion_matrix(y_true_normalized, y_pred_normalized, labels=labels)
        
        results = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'classification_report': report,
            'confusion_matrix': cm,
            'labels': labels,
            'y_true': y_true_normalized,
            'y_pred': y_pred_normalized,
            'predictions': list(zip(X, y_true_normalized, y_pred_normalized))
        }
        
        logger.info(f"Evaluation complete. Accuracy: {accuracy:.3f}, F1 (macro): {f1_macro:.3f}")
        
        return results
    
    def print_classification_report(self, results: Dict[str, Any]) -> None:
        """Print formatted classification report."""
        report = results['classification_report']
        labels = results['labels']
        
        print("\nClassification Report:")
        print("=" * 60)
        print(f"{'Class':<20} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        print("-" * 60)
        
        for label in labels:
            if label in report:
                metrics = report[label]
                print(f"{label:<20} {metrics['precision']:<10.3f} {metrics['recall']:<10.3f} "
                      f"{metrics['f1-score']:<10.3f} {metrics['support']:<10.0f}")
        
        print("-" * 60)
        macro_avg = report['macro avg']
        weighted_avg = report['weighted avg']
        print(f"{'Macro Avg':<20} {macro_avg['precision']:<10.3f} {macro_avg['recall']:<10.3f} "
              f"{macro_avg['f1-score']:<10.3f} {macro_avg['support']:<10.0f}")
        print(f"{'Weighted Avg':<20} {weighted_avg['precision']:<10.3f} {weighted_avg['recall']:<10.3f} "
              f"{weighted_avg['f1-score']:<10.3f} {weighted_avg['support']:<10.0f}")
        print("=" * 60)
        print(f"Overall Accuracy: {results['accuracy']:.3f}")
    
    def plot_confusion_matrix(self, results: Dict[str, Any], 
                            figsize: Tuple[int, int] = (10, 8),
                            save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix with proper formatting.
        
        Args:
            results: Results dictionary from evaluate().
            figsize: Figure size tuple.
            save_path: Path to save the plot. If None, displays plot.
        """
        cm = results['confusion_matrix']
        labels = results['labels']
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(cm, cmap='Blues')
        
        # Add colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel('Count', rotation=-90, va="bottom")
        
        # Set tick labels and positions
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        
        # Add text annotations
        thresh = cm.max() / 2.0
        for i in range(len(labels)):
            for j in range(len(labels)):
                text = ax.text(j, i, cm[i, j],
                             ha='center', va='center',
                             color='white' if cm[i, j] > thresh else 'black',
                             fontsize=10)
        
        # Set labels and title
        ax.set_xlabel('Predicted Labels')
        ax.set_ylabel('True Labels')
        ax.set_title('Confusion Matrix')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        else:
            plt.show()
    
    def analyze_errors(self, results: Dict[str, Any], top_n: int = 10) -> pd.DataFrame:
        """
        Analyze classification errors.
        
        Args:
            results: Results dictionary from evaluate().
            top_n: Number of top error patterns to show.
            
        Returns:
            DataFrame with error analysis.
        """
        predictions = results['predictions']
        
        # Find misclassified examples
        errors = []
        for text, true_label, pred_label in predictions:
            if true_label != pred_label:
                errors.append({
                    'text': text,
                    'true_label': true_label,
                    'predicted_label': pred_label,
                    'error_type': f"{true_label} -> {pred_label}"
                })
        
        if not errors:
            logger.info("No classification errors found!")
            return pd.DataFrame()
        
        error_df = pd.DataFrame(errors)
        
        # Count error types
        error_counts = error_df['error_type'].value_counts()
        
        print(f"\nTop {min(top_n, len(error_counts))} Error Patterns:")
        print("=" * 50)
        for i, (error_type, count) in enumerate(error_counts.head(top_n).items()):
            print(f"{i+1}. {error_type}: {count} errors")
        
        return error_df
    
    def compare_classifiers(self, 
                          X: List[str], 
                          y_true: List[str],
                          classifiers: Dict[str, Callable[[str], str]]) -> pd.DataFrame:
        """
        Compare multiple classifiers on the same dataset.
        
        Args:
            X: List of input texts.
            y_true: List of true labels.
            classifiers: Dictionary mapping classifier names to classifier functions.
            
        Returns:
            DataFrame with comparison metrics.
        """
        results = []
        
        for name, classifier_func in classifiers.items():
            logger.info(f"Evaluating {name}...")
            eval_results = self.evaluate(X, y_true, classifier_func)
            
            results.append({
                'Classifier': name,
                'Accuracy': eval_results['accuracy'],
                'F1 (Macro)': eval_results['f1_macro'],
                'F1 (Weighted)': eval_results['f1_weighted']
            })
        
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        
        print("\nClassifier Comparison:")
        print("=" * 60)
        print(comparison_df.to_string(index=False))
        
        return comparison_df


def load_data(train_path: str, test_path: str) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """
    Load training and test data from TSV files.
    
    Args:
        train_path: Path to training TSV file.
        test_path: Path to test TSV file.
        
    Returns:
        Tuple of (training_data, test_texts, test_labels).
    """
    # Load training data
    train_df = pd.read_csv(train_path, sep='\t')
    training_data = [
        {'text': row['text'], 'label': row['label']} 
        for _, row in train_df.iterrows()
    ]
    
    # Load test data
    test_df = pd.read_csv(test_path, sep='\t')
    test_texts = test_df['text'].tolist()
    test_labels = test_df['label'].tolist()
    
    return training_data, test_texts, test_labels