#!/usr/bin/env python3
"""Quick accuracy comparison on a subset of test data."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from model import ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner
from pruning.utils import count_parameters, calculate_model_size


def get_test_subset(num_samples=1000, batch_size=100):
    """Get subset of CIFAR-10 test data."""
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
    
    indices = list(range(num_samples))
    subset = Subset(testset, indices)
    
    testloader = DataLoader(
        subset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=2
    )
    
    return testloader


def quick_evaluate(model, test_loader, device='cpu'):
    """Quick evaluation on test subset."""
    model.eval()
    model.to(device)
    
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    accuracy = 100. * correct / total
    avg_loss = total_loss / len(test_loader)
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'correct': correct,
        'total': total
    }


def quick_compare(model_path, methods=['l1', 'l2'], pruning_ratio=0.3, test_samples=1000, device='cpu'):
    """Quick comparison using subset of data."""
    
    print(f"\n{'='*70}")
    print(f"QUICK ACCURACY COMPARISON")
    print(f"{'='*70}")
    print(f"Methods: {', '.join([m.upper() for m in methods])}")
    print(f"Test samples: {test_samples} (subset for speed)")
    print(f"Pruning ratio: {pruning_ratio:.1%}")
    print(f"Device: {device}\n")
    
    # Get test data
    test_loader = get_test_subset(num_samples=test_samples)
    
    results = {}
    
    for method in methods:
        print(f"\n{'-'*70}")
        print(f"Testing {method.upper()} method")
        print(f"{'-'*70}")
        
        # Load fresh model
        model = ResNet18CIFAR10(num_classes=10)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Baseline accuracy
        print(f"  Evaluating original model...")
        original_acc = quick_evaluate(model, test_loader, device)
        print(f"    Original accuracy: {original_acc['accuracy']:.2f}%")
        
        # Prune
        print(f"  Applying {method.upper()} pruning...")
        pruner = ChannelPruner(model, device=device)
        pruner.prune_by_magnitude(pruning_ratio=pruning_ratio, method=method)
        pruned_model = pruner.get_pruned_model()
        
        # Evaluate pruned
        print(f"  Evaluating pruned model...")
        pruned_acc = quick_evaluate(pruned_model, test_loader, device)
        print(f"    Pruned accuracy: {pruned_acc['accuracy']:.2f}%")
        
        # Stats
        original_params = count_parameters(model)['total']
        pruned_params = count_parameters(pruned_model)['total']
        compression = original_params / pruned_params
        accuracy_drop = original_acc['accuracy'] - pruned_acc['accuracy']
        
        results[method] = {
            'original_accuracy': original_acc['accuracy'],
            'pruned_accuracy': pruned_acc['accuracy'],
            'accuracy_drop': accuracy_drop,
            'compression_ratio': compression,
            'original_params': original_params,
            'pruned_params': pruned_params
        }
        
        print(f"    Accuracy drop: {accuracy_drop:.2f}%")
        print(f"    Compression: {compression:.2f}x")
    
    # Summary table
    print(f"\n{'='*70}")
    print(f"COMPARISON SUMMARY")
    print(f"{'='*70}\n")
    
    print(f"{'Method':<10} {'Original':<12} {'Pruned':<12} {'Drop':<10} {'Compression':<12}")
    print(f"{'-'*70}")
    
    for method, res in results.items():
        print(f"{method.upper():<10} "
              f"{res['original_accuracy']:<12.2f}% "
              f"{res['pruned_accuracy']:<12.2f}% "
              f"{res['accuracy_drop']:<10.2f}% "
              f"{res['compression_ratio']:<12.2f}x")
    
    # Winner
    print(f"\n{'='*70}")
    print(f"WINNER")
    print(f"{'='*70}\n")
    
    best = max(results.items(), key=lambda x: x[1]['pruned_accuracy'])
    print(f"   Best Method: {best[0].upper()}")
    print(f"   Pruned Accuracy: {best[1]['pruned_accuracy']:.2f}%")
    print(f"   Accuracy Drop: {best[1]['accuracy_drop']:.2f}%")
    print(f"   Compression: {best[1]['compression_ratio']:.2f}x")
    
    print(f"\n Note: This is a quick test on {test_samples} samples")
    print(f"   For full accuracy, run: python compare_accuracy.py")
    
    return results


def main():
    model_path = './models/resnet18_cifar10_best.pth'
    device = 'cpu'
    
    results = quick_compare(
        model_path=model_path,
        methods=['l1', 'l2', 'variance', 'orthogonality'],  # Test your custom orthogonality method!
        pruning_ratio=0.3,
        test_samples=1000,  # Use 1000 samples for speed
        device=device
    )
    
    print(f"\n{'='*70}")
    print(f"QUICK COMPARISON COMPLETE!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
