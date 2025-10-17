"""
Main structured pruning implementation for neural networks.
Author: Lawrencia Agbovi
Purpose: Implement channel and filter-based pruning for CNN models.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import copy


class StructuredPruner:
    """
    Main class for structured pruning of neural networks.
    Supports channel-wise and filter-wise pruning strategies.
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize the structured pruner.
        
        Args:
            model (nn.Module): The model to prune
            device (str): Device to perform pruning on
        """
        self.original_model = model
        self.device = device
        self.model = copy.deepcopy(model).to(device)
        self.pruning_history = []
        
        # Store original model stats
        self.original_params = sum(p.numel() for p in self.original_model.parameters())
        self.original_size_mb = self.original_params * 4 / (1024 ** 2)
        
        print(f"StructuredPruner initialized")
        print(f"   Original model parameters: {self.original_params:,}")
        print(f"   Original model size: {self.original_size_mb:.2f} MB")
    
    def analyze_layer_importance(self, layer: nn.Module, method: str = 'magnitude') -> torch.Tensor:
        """
        Analyze the importance of channels/filters in a layer.
        
        Args:
            layer (nn.Module): Layer to analyze
            method (str): Method for importance calculation ('magnitude', 'gradient')
            
        Returns:
            torch.Tensor: Importance scores for each channel/filter
        """
        if not isinstance(layer, (nn.Conv2d, nn.Linear)):
            raise ValueError("Layer must be Conv2d or Linear")
        
        if method == 'magnitude':
            # Calculate L2 norm of weights for each output channel/filter
            if isinstance(layer, nn.Conv2d):
                # For Conv2d: weight shape is (out_channels, in_channels, kernel_h, kernel_w)
                # Calculate norm across input channels and spatial dimensions
                importance = torch.norm(layer.weight.data.view(layer.out_channels, -1), dim=1)
            else:  # Linear layer
                # For Linear: weight shape is (out_features, in_features)
                importance = torch.norm(layer.weight.data, dim=1)
        
        elif method == 'gradient':
            # Use gradient information (requires gradients to be computed)
            if layer.weight.grad is not None:
                if isinstance(layer, nn.Conv2d):
                    importance = torch.norm(layer.weight.grad, dim=(1, 2, 3))
                else:
                    importance = torch.norm(layer.weight.grad, dim=1)
            else:
                print("Warning: No gradients found, falling back to magnitude-based importance")
                return self.analyze_layer_importance(layer, 'magnitude')
        
        else:
            raise ValueError(f"Unknown importance method: {method}")
        
        return importance
    
    def get_prunable_layers(self) -> List[Tuple[str, nn.Module]]:
        """
        Get list of layers that can be pruned.
        
        Returns:
            List of (layer_name, layer_module) tuples
        """
        prunable_layers = []
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # Skip the final classification layer to maintain output dimensions
                if 'fc' not in name.lower() or 'classifier' not in name.lower():
                    prunable_layers.append((name, module))
        
        return prunable_layers
    
    def prune_channels(self, pruning_ratio: float = 0.5, method: str = 'magnitude') -> Dict:
        """
        Perform channel-wise pruning on the model.
        
        Args:
            pruning_ratio (float): Fraction of channels to prune (0.0 to 1.0)
            method (str): Pruning method ('magnitude' or 'gradient')
            
        Returns:
            dict: Pruning results and statistics
        """
        print(f"\nStarting channel pruning...")
        print(f"   Pruning ratio: {pruning_ratio:.1%}")
        print(f"   Method: {method}")
        
        prunable_layers = self.get_prunable_layers()
        pruning_results = {
            'method': method,
            'pruning_ratio': pruning_ratio,
            'layers_pruned': {},
            'total_channels_before': 0,
            'total_channels_after': 0
        }
        
        for layer_name, layer in prunable_layers:
            if isinstance(layer, nn.Conv2d):
                original_channels = layer.out_channels
                channels_to_prune = int(original_channels * pruning_ratio)
                
                if channels_to_prune == 0:
                    continue
                
                # Calculate importance scores
                importance = self.analyze_layer_importance(layer, method)
                
                # Get indices of least important channels
                _, indices_to_prune = torch.topk(importance, channels_to_prune, largest=False)
                
                # Create mask for keeping channels
                keep_mask = torch.ones(original_channels, dtype=torch.bool)
                keep_mask[indices_to_prune] = False
                keep_indices = torch.where(keep_mask)[0]
                
                # Prune the layer weights
                new_weight = layer.weight.data[keep_indices]
                if layer.bias is not None:
                    new_bias = layer.bias.data[keep_indices]
                else:
                    new_bias = None
                
                # Update layer parameters
                new_out_channels = len(keep_indices)
                layer.out_channels = new_out_channels
                layer.weight = nn.Parameter(new_weight)
                if new_bias is not None:
                    layer.bias = nn.Parameter(new_bias)
                
                pruning_results['layers_pruned'][layer_name] = {
                    'original_channels': original_channels,
                    'pruned_channels': new_out_channels,
                    'channels_removed': channels_to_prune,
                    'pruning_ratio': channels_to_prune / original_channels
                }
                
                pruning_results['total_channels_before'] += original_channels
                pruning_results['total_channels_after'] += new_out_channels
                
                print(f"   {layer_name}: {original_channels} → {new_out_channels} channels")
        
        # Calculate overall statistics
        total_params_after = sum(p.numel() for p in self.model.parameters())
        size_after_mb = total_params_after * 4 / (1024 ** 2)
        
        pruning_results.update({
            'params_before': self.original_params,
            'params_after': total_params_after,
            'compression_ratio': self.original_params / total_params_after,
            'size_before_mb': self.original_size_mb,
            'size_after_mb': size_after_mb,
            'size_reduction': (self.original_size_mb - size_after_mb) / self.original_size_mb
        })
        
        self.pruning_history.append(pruning_results)
        
        print(f"\nPruning Results:")
        print(f"   Parameters: {self.original_params:,} → {total_params_after:,}")
        print(f"   Compression ratio: {pruning_results['compression_ratio']:.2f}x")
        print(f"   Size reduction: {pruning_results['size_reduction']:.1%}")
        print(f"   Model size: {self.original_size_mb:.2f} → {size_after_mb:.2f} MB")
        
        return pruning_results
    
    def get_pruned_model(self) -> nn.Module:
        """
        Get the pruned model.
        
        Returns:
            nn.Module: Pruned model
        """
        return self.model
    
    def save_pruned_model(self, filepath: str, pruning_results: Dict = None):
        """
        Save the pruned model with pruning information.
        
        Args:
            filepath (str): Path to save the model
            pruning_results (dict): Pruning results to save with model
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'pruning_history': self.pruning_history,
            'original_params': self.original_params,
            'pruned_params': sum(p.numel() for p in self.model.parameters()),
        }
        
        if pruning_results:
            checkpoint['latest_pruning_results'] = pruning_results
        
        torch.save(checkpoint, filepath)
        print(f"Pruned model saved to {filepath}")
    
    def get_model_summary(self) -> Dict:
        """
        Get comprehensive summary of model before and after pruning.
        
        Returns:
            dict: Model comparison summary
        """
        current_params = sum(p.numel() for p in self.model.parameters())
        current_size_mb = current_params * 4 / (1024 ** 2)
        
        return {
            'original': {
                'parameters': self.original_params,
                'size_mb': self.original_size_mb
            },
            'current': {
                'parameters': current_params,
                'size_mb': current_size_mb
            },
            'compression': {
                'ratio': self.original_params / current_params,
                'size_reduction_percent': (self.original_size_mb - current_size_mb) / self.original_size_mb * 100,
                'parameter_reduction_percent': (self.original_params - current_params) / self.original_params * 100
            },
            'pruning_operations': len(self.pruning_history)
        }


if __name__ == "__main__":
    # Test the pruning functionality
    print("Testing Structured Pruning...")
    print("=" * 50)
    
    # Create a simple test model
    test_model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 10)
    )
    
    # Initialize pruner
    pruner = StructuredPruner(test_model)
    
    # Test pruning
    results = pruner.prune_channels(pruning_ratio=0.3)
    
    # Get summary
    summary = pruner.get_model_summary()
    print(f"\nModel Summary:")
    print(f"Compression ratio: {summary['compression']['ratio']:.2f}x")
    print(f"Size reduction: {summary['compression']['size_reduction_percent']:.1f}%")
    
    print("\nPruning test completed successfully!")