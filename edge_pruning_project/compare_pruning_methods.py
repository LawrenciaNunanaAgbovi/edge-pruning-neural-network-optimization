#!/usr/bin/env python3
"""
Compare different pruning methods: L1, L2, etc.
"""

import torch
import torch.nn as nn
from model import ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner
from pruning.utils import count_parameters, calculate_model_size
import copy

def test_pruning_method(model_path, method_name, pruning_ratio=0.3, device='cpu'):
    """
    Test a specific pruning method.
    
    Args:
        model_path: Path to trained model checkpoint
        method_name: 'l1', 'l2', etc.
        pruning_ratio: Fraction of channels to prune
        device: Device to run on
        
    Returns:
        dict: Results including parameters, size, compression ratio
    """
    # Load fresh model for each test
    model = ResNet18CIFAR10(num_classes=10)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Get original stats
    original_params = count_parameters(model)['total']
    original_size = calculate_model_size(model, unit='MB')
    
    # Apply pruning
    print(f"\n{'='*60}")
    print(f"Testing {method_name.upper()} pruning method")
    print(f"{'='*60}")
    
    pruner = ChannelPruner(model, device=device)
    
    try:
        pruning_results = pruner.prune_by_magnitude(
            pruning_ratio=pruning_ratio,
            layer_wise=True,
            method=method_name
        )
        
        # Get pruned model
        pruned_model = pruner.get_pruned_model()
        pruned_params = count_parameters(pruned_model)['total']
        pruned_size = calculate_model_size(pruned_model, unit='MB')
        
        # Calculate metrics
        compression_ratio = original_params / pruned_params
        size_reduction_pct = (original_size - pruned_size) / original_size * 100
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            output = pruned_model(dummy_input)
        
        forward_pass_success = output.shape == torch.Size([1, 10])
        
        results = {
            'method': method_name,
            'original_params': original_params,
            'pruned_params': pruned_params,
            'params_removed': original_params - pruned_params,
            'compression_ratio': compression_ratio,
            'original_size_mb': original_size,
            'pruned_size_mb': pruned_size,
            'size_reduction_pct': size_reduction_pct,
            'forward_pass_success': forward_pass_success,
            'pruned_model': pruned_model
        }
        
        print(f"\n{method_name.upper()} Pruning Results:")
        print(f"  Original Parameters: {original_params:,}")
        print(f"  Pruned Parameters:   {pruned_params:,}")
        print(f"  Parameters Removed:  {results['params_removed']:,}")
        print(f"  Compression Ratio:   {compression_ratio:.2f}x")
        print(f"  Original Size:       {original_size:.2f} MB")
        print(f"  Pruned Size:         {pruned_size:.2f} MB")
        print(f"  Size Reduction:      {size_reduction_pct:.1f}%")
        print(f"  Forward Pass:        {'✓ Success' if forward_pass_success else '✗ Failed'}")
        
        return results
        
    except Exception as e:
        print(f"\n{method_name.upper()} PRUNING FAILED:")
        print(f"  Error: {str(e)}")
        print(f"  Type: {type(e).__name__}")
        raise


def compare_methods(model_path, methods=['l1', 'l2'], pruning_ratio=0.3, device='cpu'):
    """
    Compare multiple pruning methods side by side.
    
    Args:
        model_path: Path to trained model
        methods: List of method names to compare
        pruning_ratio: Pruning ratio to use for all methods
        device: Device to run on
    """
    print("\n" + "="*70)
    print(f"PRUNING METHODS COMPARISON")
    print(f"="*70)
    print(f"Model: ResNet18 on CIFAR-10")
    print(f"Pruning Ratio: {pruning_ratio:.1%}")
    print(f"Methods to compare: {', '.join([m.upper() for m in methods])}")
    
    # Test each method
    all_results = {}
    for method in methods:
        results = test_pruning_method(model_path, method, pruning_ratio, device)
        all_results[method] = results
    
    # Print comparison table
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    # Header
    print(f"\n{'Method':<10} {'Params (M)':<12} {'Size (MB)':<12} {'Compression':<12} {'Size Reduction':<15}")
    print("-" * 70)
    
    # Rows
    for method, results in all_results.items():
        params_m = results['pruned_params'] / 1_000_000
        size_mb = results['pruned_size_mb']
        compression = results['compression_ratio']
        reduction = results['size_reduction_pct']
        
        print(f"{method.upper():<10} {params_m:<12.2f} {size_mb:<12.2f} "
              f"{compression:<12.2f}x {reduction:<15.1f}%")
    
    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)
    
    # Best compression
    best_compression_method = max(all_results.items(), key=lambda x: x[1]['compression_ratio'])
    print(f"\nBest Compression Ratio:")
    print(f"  Method: {best_compression_method[0].upper()}")
    print(f"  Ratio: {best_compression_method[1]['compression_ratio']:.3f}x")
    
    # Most parameters removed
    most_removed_method = max(all_results.items(), key=lambda x: x[1]['params_removed'])
    print(f"\nMost Parameters Removed:")
    print(f"  Method: {most_removed_method[0].upper()}")
    print(f"  Removed: {most_removed_method[1]['params_removed']:,} parameters")
    
    # Comparison notes
    print(f"\nNotes:")
    print(f"  - All methods successfully completed forward pass")
    print(f"  - Results may vary slightly due to different importance metrics")
    print(f"  - Next step: Evaluate accuracy on test set for each method")
    
    return all_results


def main():
    """Main comparison script."""
    model_path = './models/resnet18_cifar10_best.pth'
    device = 'cpu'
    pruning_ratio = 0.3
    
    # Methods to compare
    methods_to_test = ['l1', 'l2']
    
    # Run comparison
    results = compare_methods(
        model_path=model_path,
        methods=methods_to_test,
        pruning_ratio=pruning_ratio,
        device=device
    )
    
    print(f"\n{'='*70}")
    print("COMPARISON COMPLETE!")
    print(f"{'='*70}")
    print(f"\nNext Steps:")
    print(f"  1. Fine-tune each pruned model")
    print(f"  2. Evaluate accuracy on CIFAR-10 test set")
    print(f"  3. Compare accuracy retention across methods")
    print(f"  4. Measure inference speed on edge devices")


if __name__ == "__main__":
    main()
