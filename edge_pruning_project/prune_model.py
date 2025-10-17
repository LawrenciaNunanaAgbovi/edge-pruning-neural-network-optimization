"""
Script to apply structured pruning to trained ResNet18 model.
Author: Lawrencia Agbovi
Purpose: Prune the current trained model and analyze results.
"""

import torch
import torch.nn as nn
import argparse
import os
from model import create_model, load_model, ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner
from pruning.utils import compare_models, prune_model_summary
from dataloader import create_cifar10_loaders
from metrics import evaluate_model


def load_trained_model(model_path: str, device: str = 'cpu') -> nn.Module:
    """Load the trained ResNet18 model."""
    print(f"Loading trained model from {model_path}")
    
    # Create base model
    model = create_model('resnet18', pretrained=False, num_classes=10)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Model loaded successfully")
    return model


def evaluate_baseline(model: nn.Module, device: str = 'cpu') -> dict:
    """Evaluate the baseline model performance."""
    print(f"\nEvaluating baseline model...")
    
    # Load test data
    _, test_loader, _ = create_cifar10_loaders(batch_size=128)
    
    # Evaluate
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, detailed_metrics = evaluate_model(
        model, test_loader, criterion, device, num_classes=10
    )
    
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'detailed_metrics': detailed_metrics
    }
    
    print(f"   Baseline accuracy: {test_acc:.2f}%")
    print(f"   Baseline loss: {test_loss:.4f}")
    
    return results


def prune_model(model: nn.Module, pruning_ratio: float = 0.3, device: str = 'cpu') -> tuple:
    """Apply channel pruning to the model."""
    print(f"\nApplying channel pruning...")
    print(f"   Pruning ratio: {pruning_ratio:.1%}")
    
    # Initialize pruner
    pruner = ChannelPruner(model, device=device)
    
    # Apply pruning
    pruning_results = pruner.prune_by_magnitude(
        pruning_ratio=pruning_ratio, 
        layer_wise=True
    )
    
    # Get pruned model
    pruned_model = pruner.get_pruned_model()
    
    return pruned_model, pruning_results, pruner


def evaluate_pruned_model(pruned_model: nn.Module, device: str = 'cpu') -> dict:
    """Evaluate the pruned model performance."""
    print(f"\nEvaluating pruned model...")
    
    # Load test data
    _, test_loader, _ = create_cifar10_loaders(batch_size=128)
    
    # Evaluate
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, detailed_metrics = evaluate_model(
        pruned_model, test_loader, criterion, device, num_classes=10
    )
    
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'detailed_metrics': detailed_metrics
    }
    
    print(f"   Pruned accuracy: {test_acc:.2f}%")
    print(f"   Pruned loss: {test_loss:.4f}")
    
    return results


def compare_and_analyze(original_model: nn.Module, pruned_model: nn.Module, 
                       baseline_results: dict, pruned_results: dict) -> dict:
    """Compare original and pruned models."""
    print(f"\nComparing models...")
    
    # Model comparison
    comparison = compare_models(original_model, pruned_model)
    
    # Performance comparison
    accuracy_drop = baseline_results['test_accuracy'] - pruned_results['test_accuracy']
    
    analysis = {
        'model_comparison': comparison,
        'performance': {
            'baseline_accuracy': baseline_results['test_accuracy'],
            'pruned_accuracy': pruned_results['test_accuracy'],
            'accuracy_drop': accuracy_drop,
            'accuracy_retention': pruned_results['test_accuracy'] / baseline_results['test_accuracy'],
            'baseline_loss': baseline_results['test_loss'],
            'pruned_loss': pruned_results['test_loss']
        }
    }
    
    print(f"\nPruning Analysis Results:")
    print(f"   Compression ratio: {comparison['compression_ratio']:.2f}x")
    print(f"   Size reduction: {comparison['size']['reduction_percent']:.1f}%")
    print(f"   Parameter reduction: {comparison['parameters']['reduction_percent']:.1f}%")
    print(f"   Accuracy: {baseline_results['test_accuracy']:.2f}% → {pruned_results['test_accuracy']:.2f}%")
    print(f"   Accuracy drop: {accuracy_drop:.2f}%")
    print(f"   Accuracy retention: {analysis['performance']['accuracy_retention']:.1%}")
    
    return analysis


def save_pruning_results(pruned_model: nn.Module, pruning_results: dict, 
                        analysis: dict, save_dir: str = './models'):
    """Save pruning results and analysis."""
    print(f"\nSaving pruning results...")
    
    # Save pruned model
    pruned_model_path = os.path.join(save_dir, 'resnet18_pruned.pth')
    torch.save({
        'model_state_dict': pruned_model.state_dict(),
        'pruning_results': pruning_results,
        'analysis': analysis
    }, pruned_model_path)
    
    # Save analysis report
    import json
    analysis_path = os.path.join(save_dir, 'pruning_analysis.json')
    
    # Convert tensors to lists for JSON serialization
    def convert_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_tensors(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_tensors(v) for v in obj]
        else:
            return obj
    
    json_analysis = convert_tensors(analysis)
    
    with open(analysis_path, 'w') as f:
        json.dump(json_analysis, f, indent=2)
    
    print(f"   Pruned model saved: {pruned_model_path}")
    print(f"   Analysis saved: {analysis_path}")


def main():
    """Main pruning experiment."""
    parser = argparse.ArgumentParser(description='Prune trained ResNet18 model')
    parser.add_argument('--model-path', type=str, 
                       default='./models/resnet18_cifar10_best.pth',
                       help='Path to trained model')
    parser.add_argument('--pruning-ratio', type=float, default=0.3,
                       help='Fraction of channels to prune (0.0-1.0)')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use for computation')
    parser.add_argument('--save-dir', type=str, default='./models',
                       help='Directory to save results')
    
    args = parser.parse_args()
    
    print("STRUCTURED NEURAL NETWORK PRUNING EXPERIMENT")
    print("=" * 60)
    print(f"Model path: {args.model_path}")
    print(f"Pruning ratio: {args.pruning_ratio:.1%}")
    print(f"Device: {args.device}")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"ERROR: Model file not found: {args.model_path}")
        print("   Please train a model first using: python main.py --mode train")
        return
    
    # Load trained model
    device = torch.device(args.device)
    original_model = load_trained_model(args.model_path, device)
    
    # Print original model summary
    print(f"\nOriginal Model Summary:")
    print(prune_model_summary(original_model, detailed=False))
    
    # Evaluate baseline
    baseline_results = evaluate_baseline(original_model, device)
    
    # Apply pruning
    pruned_model, pruning_results, pruner = prune_model(
        original_model, args.pruning_ratio, device
    )
    
    # Print pruned model summary
    print(f"\nPruned Model Summary:")
    print(prune_model_summary(pruned_model, detailed=False))
    
    # Evaluate pruned model
    pruned_results = evaluate_pruned_model(pruned_model, device)
    
    # Compare and analyze
    analysis = compare_and_analyze(
        original_model, pruned_model, baseline_results, pruned_results
    )
    
    # Save results
    save_pruning_results(pruned_model, pruning_results, analysis, args.save_dir)
    
    print(f"\nPruning experiment completed successfully!")
    print(f"   Check {args.save_dir} for saved results")


if __name__ == "__main__":
    main()