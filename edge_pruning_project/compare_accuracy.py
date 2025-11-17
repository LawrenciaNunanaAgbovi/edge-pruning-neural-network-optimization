#!/usr/bin/env python3
"""
Compare accuracy of different pruning methods on CIFAR-10 test set.
This script evaluates L1, L2, and other pruning methods to find which
preserves accuracy best.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner
from pruning.utils import count_parameters, calculate_model_size
import time


def get_test_loader(batch_size=128):
    """Get CIFAR-10 test data loader."""
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    testset = datasets.CIFAR10(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform_test
    )
    
    testloader = DataLoader(
        testset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=2
    )
    
    return testloader


def evaluate_model(model, test_loader, device='cpu'):
    """
    Evaluate model accuracy on test set.
    
    Args:
        model: PyTorch model to evaluate
        test_loader: DataLoader for test set
        device: Device to run on
        
    Returns:
        dict: Contains accuracy, loss, and inference time
    """
    model.eval()
    model.to(device)
    
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    start_time = time.time()
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Progress indicator
            if (batch_idx + 1) % 20 == 0:
                print(f'  Batch [{batch_idx + 1}/{len(test_loader)}] '
                      f'Acc: {100.*correct/total:.2f}%')
    
    end_time = time.time()
    inference_time = end_time - start_time
    
    accuracy = 100. * correct / total
    avg_loss = total_loss / len(test_loader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'correct': correct,
        'total': total,
        'inference_time': inference_time,
        'samples_per_second': total / inference_time
    }


def prune_and_evaluate(model_path, method_name, pruning_ratio, test_loader, device='cpu'):
    """
    Prune a model using specified method and evaluate its accuracy.
    
    Args:
        model_path: Path to trained model checkpoint
        method_name: Pruning method ('l1', 'l2', etc.)
        pruning_ratio: Fraction of channels to prune
        test_loader: DataLoader for test set
        device: Device to run on
        
    Returns:
        dict: Results including accuracy, compression, etc.
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING {method_name.upper()} PRUNING")
    print(f"{'='*70}")
    
    # Load fresh model
    model = ResNet18CIFAR10(num_classes=10)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Get baseline accuracy (before pruning)
    print(f"\n1. Evaluating ORIGINAL model (before pruning)...")
    original_results = evaluate_model(model, test_loader, device)
    original_params = count_parameters(model)['total']
    original_size = calculate_model_size(model, unit='MB')
    
    print(f"\nOriginal Model Performance:")
    print(f"  Accuracy: {original_results['accuracy']:.2f}%")
    print(f"  Loss: {original_results['loss']:.4f}")
    print(f"  Parameters: {original_params:,}")
    print(f"  Size: {original_size:.2f} MB")
    print(f"  Inference Time: {original_results['inference_time']:.2f}s")
    print(f"  Speed: {original_results['samples_per_second']:.1f} samples/sec")
    
    # Apply pruning
    print(f"\n2. Applying {method_name.upper()} pruning (ratio: {pruning_ratio:.1%})...")
    pruner = ChannelPruner(model, device=device)
    
    pruning_results = pruner.prune_by_magnitude(
        pruning_ratio=pruning_ratio,
        layer_wise=True,
        method=method_name
    )
    
    # Get pruned model
    pruned_model = pruner.get_pruned_model()
    pruned_params = count_parameters(pruned_model)['total']
    pruned_size = calculate_model_size(pruned_model, unit='MB')
    
    print(f"\nPruned Model Stats:")
    print(f"  Parameters: {original_params:,} → {pruned_params:,}")
    print(f"  Compression: {original_params/pruned_params:.2f}x")
    print(f"  Size: {original_size:.2f} MB → {pruned_size:.2f} MB")
    
    # Evaluate pruned model
    print(f"\n3. Evaluating PRUNED model (after pruning, before fine-tuning)...")
    pruned_results = evaluate_model(pruned_model, test_loader, device)
    
    print(f"\nPruned Model Performance:")
    print(f"  Accuracy: {pruned_results['accuracy']:.2f}%")
    print(f"  Loss: {pruned_results['loss']:.4f}")
    print(f"  Inference Time: {pruned_results['inference_time']:.2f}s")
    print(f"  Speed: {pruned_results['samples_per_second']:.1f} samples/sec")
    
    # Calculate accuracy drop
    accuracy_drop = original_results['accuracy'] - pruned_results['accuracy']
    accuracy_retention = (pruned_results['accuracy'] / original_results['accuracy']) * 100
    speedup = original_results['inference_time'] / pruned_results['inference_time']
    
    print(f"\nImpact Analysis:")
    print(f"  Accuracy Drop: {accuracy_drop:.2f}% ({original_results['accuracy']:.2f}% → {pruned_results['accuracy']:.2f}%)")
    print(f"  Accuracy Retention: {accuracy_retention:.1f}%")
    print(f"  Speedup: {speedup:.2f}x")
    
    return {
        'method': method_name,
        'original_accuracy': original_results['accuracy'],
        'pruned_accuracy': pruned_results['accuracy'],
        'accuracy_drop': accuracy_drop,
        'accuracy_retention': accuracy_retention,
        'original_params': original_params,
        'pruned_params': pruned_params,
        'compression_ratio': original_params / pruned_params,
        'original_size_mb': original_size,
        'pruned_size_mb': pruned_size,
        'original_inference_time': original_results['inference_time'],
        'pruned_inference_time': pruned_results['inference_time'],
        'speedup': speedup,
        'pruned_model': pruned_model
    }


def compare_methods_accuracy(model_path, methods=['l1', 'l2'], pruning_ratio=0.3, device='cpu'):
    """
    Compare accuracy of multiple pruning methods.
    
    Args:
        model_path: Path to trained model
        methods: List of pruning methods to compare
        pruning_ratio: Pruning ratio for all methods
        device: Device to run on
    """
    print("\n" + "="*70)
    print(f"ACCURACY COMPARISON: {' vs '.join([m.upper() for m in methods])}")
    print(f"="*70)
    print(f"Model: ResNet18 CIFAR-10")
    print(f"Pruning Ratio: {pruning_ratio:.1%}")
    print(f"Device: {device}")
    
    # Get test data
    print(f"\nLoading CIFAR-10 test set...")
    test_loader = get_test_loader(batch_size=128)
    print(f"  Test samples: {len(test_loader.dataset)}")
    
    # Test each method
    all_results = {}
    for method in methods:
        results = prune_and_evaluate(model_path, method, pruning_ratio, test_loader, device)
        all_results[method] = results
    
    # Print comparison table
    print("\n" + "="*70)
    print("FINAL COMPARISON TABLE")
    print("="*70)
    
    print(f"\n{'Method':<8} {'Orig Acc':<10} {'Pruned Acc':<12} {'Drop':<8} {'Retention':<10} {'Compression':<12} {'Speedup':<8}")
    print("-" * 70)
    
    for method, results in all_results.items():
        print(f"{method.upper():<8} "
              f"{results['original_accuracy']:<10.2f}% "
              f"{results['pruned_accuracy']:<12.2f}% "
              f"{results['accuracy_drop']:<8.2f}% "
              f"{results['accuracy_retention']:<10.1f}% "
              f"{results['compression_ratio']:<12.2f}x "
              f"{results['speedup']:<8.2f}x")
    
    # Determine winner
    print("\n" + "="*70)
    print("WINNER ANALYSIS")
    print("="*70)
    
    best_accuracy = max(all_results.items(), key=lambda x: x[1]['pruned_accuracy'])
    best_retention = max(all_results.items(), key=lambda x: x[1]['accuracy_retention'])
    least_drop = min(all_results.items(), key=lambda x: x[1]['accuracy_drop'])
    best_compression = max(all_results.items(), key=lambda x: x[1]['compression_ratio'])
    fastest = max(all_results.items(), key=lambda x: x[1]['speedup'])
    
    print(f"\nBest Pruned Accuracy:")
    print(f"  🏆 {best_accuracy[0].upper()}: {best_accuracy[1]['pruned_accuracy']:.2f}%")
    
    print(f"\nBest Accuracy Retention:")
    print(f"  🏆 {best_retention[0].upper()}: {best_retention[1]['accuracy_retention']:.2f}%")
    
    print(f"\nSmallest Accuracy Drop:")
    print(f"  🏆 {least_drop[0].upper()}: {least_drop[1]['accuracy_drop']:.2f}%")
    
    print(f"\nBest Compression:")
    print(f"  🏆 {best_compression[0].upper()}: {best_compression[1]['compression_ratio']:.3f}x")
    
    print(f"\nFastest Inference:")
    print(f"  🏆 {fastest[0].upper()}: {fastest[1]['speedup']:.2f}x speedup")
    
    # Overall recommendation
    print(f"\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)
    
    # Calculate which method is better overall
    if best_accuracy[0] == best_retention[0]:
        print(f"\n✅ BEST METHOD: {best_accuracy[0].upper()}")
        print(f"   - Highest accuracy after pruning: {best_accuracy[1]['pruned_accuracy']:.2f}%")
        print(f"   - Best accuracy retention: {best_retention[1]['accuracy_retention']:.2f}%")
        print(f"   - Compression: {best_accuracy[1]['compression_ratio']:.2f}x")
        print(f"   - Speedup: {best_accuracy[1]['speedup']:.2f}x")
    else:
        print(f"\n📊 MIXED RESULTS:")
        print(f"   - Best accuracy: {best_accuracy[0].upper()} ({best_accuracy[1]['pruned_accuracy']:.2f}%)")
        print(f"   - Best retention: {best_retention[0].upper()} ({best_retention[1]['accuracy_retention']:.2f}%)")
        print(f"   - Choose based on your priority (accuracy vs compression)")
    
    return all_results


def main():
    """Main accuracy comparison."""
    model_path = './models/resnet18_cifar10_best.pth'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pruning_ratio = 0.3
    
    print(f"\nUsing device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Compare all four methods
    methods_to_compare = ['l1', 'l2', 'variance', 'orthogonality']
    
    results = compare_methods_accuracy(
        model_path=model_path,
        methods=methods_to_compare,
        pruning_ratio=pruning_ratio,
        device=device
    )
    
    print(f"\n{'='*70}")
    print("ACCURACY COMPARISON COMPLETE!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
