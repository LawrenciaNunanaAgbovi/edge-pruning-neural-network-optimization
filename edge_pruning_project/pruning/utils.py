"""
Utility functions for structured pruning.
Author: Lawrencia Agbovi
Purpose: Helper functions for model analysis and pruning operations.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count total and trainable parameters in a model.
    
    Args:
        model (nn.Module): Model to analyze
        
    Returns:
        dict: Parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def calculate_model_size(model: nn.Module, unit: str = 'MB') -> float:
    """
    Calculate model size in specified unit.
    
    Args:
        model (nn.Module): Model to analyze
        unit (str): Size unit ('MB', 'KB', 'GB')
        
    Returns:
        float: Model size in specified unit
    """
    param_count = sum(p.numel() for p in model.parameters())
    
    # Assume 32-bit floats (4 bytes per parameter)
    size_bytes = param_count * 4
    
    if unit.upper() == 'KB':
        return size_bytes / 1024
    elif unit.upper() == 'MB':
        return size_bytes / (1024 ** 2)
    elif unit.upper() == 'GB':
        return size_bytes / (1024 ** 3)
    else:
        return size_bytes


def analyze_layer_sizes(model: nn.Module) -> List[Dict]:
    """
    Analyze the parameter count for each layer.
    
    Args:
        model (nn.Module): Model to analyze
        
    Returns:
        list: List of layer information dictionaries
    """
    layer_info = []
    
    for name, module in model.named_modules():
        if len(list(module.parameters())) > 0:
            params = sum(p.numel() for p in module.parameters())
            size_mb = params * 4 / (1024 ** 2)
            
            layer_info.append({
                'name': name,
                'type': type(module).__name__,
                'parameters': params,
                'size_mb': size_mb
            })
    
    return sorted(layer_info, key=lambda x: x['parameters'], reverse=True)


def compare_models(original: nn.Module, pruned: nn.Module) -> Dict:
    """
    Compare original and pruned models.
    
    Args:
        original (nn.Module): Original model
        pruned (nn.Module): Pruned model
        
    Returns:
        dict: Comparison results
    """
    orig_params = count_parameters(original)
    pruned_params = count_parameters(pruned)
    
    orig_size = calculate_model_size(original)
    pruned_size = calculate_model_size(pruned)
    
    return {
        'parameters': {
            'original': orig_params['total'],
            'pruned': pruned_params['total'],
            'reduction': orig_params['total'] - pruned_params['total'],
            'reduction_percent': (orig_params['total'] - pruned_params['total']) / orig_params['total'] * 100
        },
        'size': {
            'original_mb': orig_size,
            'pruned_mb': pruned_size,
            'reduction_mb': orig_size - pruned_size,
            'reduction_percent': (orig_size - pruned_size) / orig_size * 100
        },
        'compression_ratio': orig_params['total'] / pruned_params['total']
    }


def prune_model_summary(model: nn.Module, detailed: bool = False) -> str:
    """
    Generate a summary string for a model.
    
    Args:
        model (nn.Module): Model to summarize
        detailed (bool): Include layer-by-layer breakdown
        
    Returns:
        str: Model summary
    """
    params = count_parameters(model)
    size_mb = calculate_model_size(model)
    
    summary = f"Model Summary:\n"
    summary += f"  Total Parameters: {params['total']:,}\n"
    summary += f"  Trainable Parameters: {params['trainable']:,}\n"
    summary += f"  Model Size: {size_mb:.2f} MB\n"
    
    if detailed:
        summary += f"\nLayer Breakdown:\n"
        layers = analyze_layer_sizes(model)
        for layer in layers[:10]:  # Show top 10 largest layers
            summary += f"  {layer['name']}: {layer['parameters']:,} params ({layer['size_mb']:.2f} MB)\n"
    
    return summary


def validate_pruning_ratio(ratio: float) -> float:
    """
    Validate and clamp pruning ratio to safe range.
    
    Args:
        ratio (float): Pruning ratio to validate
        
    Returns:
        float: Validated ratio
    """
    if ratio < 0:
        print(f"Warning: Pruning ratio {ratio} is negative, setting to 0")
        return 0.0
    elif ratio >= 1:
        print(f"Warning: Pruning ratio {ratio} is too high, setting to 0.9")
        return 0.9
    else:
        return ratio


def get_conv_layer_info(model: nn.Module) -> List[Dict]:
    """
    Get information about convolutional layers in the model.
    
    Args:
        model (nn.Module): Model to analyze
        
    Returns:
        list: List of conv layer information
    """
    conv_info = []
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            params = module.weight.numel()
            if module.bias is not None:
                params += module.bias.numel()
            
            conv_info.append({
                'name': name,
                'in_channels': module.in_channels,
                'out_channels': module.out_channels,
                'kernel_size': module.kernel_size,
                'stride': module.stride,
                'padding': module.padding,
                'parameters': params,
                'output_features': module.out_channels
            })
    
    return conv_info


def estimate_flops_reduction(original_model: nn.Module, pruned_model: nn.Module) -> Dict:
    """
    Estimate FLOPS reduction from pruning (simplified calculation).
    
    Args:
        original_model (nn.Module): Original model
        pruned_model (nn.Module): Pruned model
        
    Returns:
        dict: FLOPS estimation
    """
    def count_conv_flops(model):
        """Simple FLOPS counting for conv layers."""
        total_flops = 0
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                # Simplified: kernel_size * in_channels * out_channels * output_spatial_size
                # Assuming 32x32 input for CIFAR-10
                kernel_flops = module.kernel_size[0] * module.kernel_size[1]
                output_spatial = 32 * 32  # Simplified assumption
                total_flops += kernel_flops * module.in_channels * module.out_channels * output_spatial
        return total_flops
    
    orig_flops = count_conv_flops(original_model)
    pruned_flops = count_conv_flops(pruned_model)
    
    return {
        'original_flops': orig_flops,
        'pruned_flops': pruned_flops,
        'flops_reduction': orig_flops - pruned_flops,
        'flops_reduction_percent': (orig_flops - pruned_flops) / orig_flops * 100,
        'speedup_estimate': orig_flops / pruned_flops
    }


if __name__ == "__main__":
    # Test utilities
    print("Testing Pruning Utilities...")
    print("=" * 50)
    
    # Create test model
    test_model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 10)
    )
    
    # Test parameter counting
    params = count_parameters(test_model)
    print(f"Parameters: {params}")
    
    # Test size calculation
    size_mb = calculate_model_size(test_model)
    print(f"Model size: {size_mb:.2f} MB")
    
    # Test layer analysis
    layers = analyze_layer_sizes(test_model)
    print(f"Found {len(layers)} layers with parameters")
    
    # Test summary
    summary = prune_model_summary(test_model)
    print(f"\n{summary}")
    
    print("\nUtility tests completed!")