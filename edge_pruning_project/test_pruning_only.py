#!/usr/bin/env python3
"""
Test script for pruning only (skips baseline evaluation for speed)
"""

import torch
import torch.nn as nn
from model import ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner

def count_parameters(model):
    """Count total parameters in model"""
    return sum(p.numel() for p in model.parameters())

def model_size_mb(model):
    """Calculate model size in MB"""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)

def main():
    print("PRUNING TEST")
    print("=" * 50)
    
    # Load model
    device = 'cpu'
    model = ResNet18CIFAR10(num_classes=10)
    checkpoint = torch.load('./models/resnet18_cifar10_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully")
    
    # Original model stats
    original_params = count_parameters(model)
    original_size = model_size_mb(model)
    print(f"\nOriginal Model:")
    print(f"  Parameters: {original_params:,}")
    print(f"  Size: {original_size:.2f} MB")
    
    # Apply pruning
    print(f"\nApplying channel pruning...")
    pruner = ChannelPruner(model, device=device)
    
    try:
        pruning_results = pruner.prune_by_magnitude(
            pruning_ratio=0.3, 
            layer_wise=True
        )
        
        # Get pruned model stats
        pruned_model = pruner.get_pruned_model()
        pruned_params = count_parameters(pruned_model)
        pruned_size = model_size_mb(pruned_model)
        
        print(f"\nPruning Results:")
        print(f"  Original parameters: {original_params:,}")
        print(f"  Pruned parameters: {pruned_params:,}")
        print(f"  Compression ratio: {original_params/pruned_params:.2f}x")
        print(f"  Size reduction: {(original_size-pruned_size)/original_size*100:.1f}%")
        
        # Test forward pass with dummy input
        print(f"\nTesting forward pass...")
        dummy_input = torch.randn(1, 3, 32, 32)
        
        with torch.no_grad():
            output = pruned_model(dummy_input)
            print(f"Forward pass successful!")
            print(f"  Input shape: {dummy_input.shape}")
            print(f"  Output shape: {output.shape}")
        
        print(f"\nPRUNING TEST COMPLETED SUCCESSFULLY!")
        
    except Exception as e:
        print(f"\nPRUNING FAILED:")
        print(f"  Error: {str(e)}")
        print(f"  Type: {type(e).__name__}")
        raise

if __name__ == "__main__":
    main()