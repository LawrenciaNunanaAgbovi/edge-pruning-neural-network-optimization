"""Structured pruning implementation for neural networks."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import copy


class StructuredPruner:
    """Base class for structured pruning operations."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        self.original_model = model
        self.device = device
        self.model = copy.deepcopy(model).to(device)
        self.pruning_history = []
        
        self.original_params = sum(p.numel() for p in self.original_model.parameters())
        self.original_size_mb = self.original_params * 4 / (1024 ** 2)
        
        print(f"StructuredPruner initialized")
        print(f"   Original model parameters: {self.original_params:,}")
        print(f"   Original model size: {self.original_size_mb:.2f} MB")
    
    def analyze_layer_importance(self, layer: nn.Module, method: str = 'l2', data_loader=None) -> torch.Tensor:
        """Calculate channel importance using different metrics."""
        if not isinstance(layer, (nn.Conv2d, nn.Linear)):
            raise ValueError("Layer must be Conv2d or Linear")
        
        if method in ['l1', 'L1']:
            if isinstance(layer, nn.Conv2d):
                weight_reshaped = layer.weight.data.view(layer.out_channels, -1)
                importance = torch.sum(torch.abs(weight_reshaped), dim=1)
            else:
                importance = torch.sum(torch.abs(layer.weight.data), dim=1)
        
        elif method in ['l2', 'L2', 'magnitude']:
            if isinstance(layer, nn.Conv2d):
                importance = torch.norm(layer.weight.data.view(layer.out_channels, -1), dim=1)
            else:
                importance = torch.norm(layer.weight.data, dim=1)
        
        elif method == 'gradient':
            if layer.weight.grad is not None:
                if isinstance(layer, nn.Conv2d):
                    importance = torch.norm(layer.weight.grad, dim=(1, 2, 3))
                else:
                    importance = torch.norm(layer.weight.grad, dim=1)
            else:
                print("Warning: No gradients found, falling back to L2 norm")
                return self.analyze_layer_importance(layer, 'l2')
        
        elif method in ['activation', 'dropout']:
            if data_loader is None:
                print("Warning: activation-based method requires data_loader, falling back to L2")
                return self.analyze_layer_importance(layer, 'l2')
            importance = self._calculate_activation_importance(layer, data_loader)
        
        elif method in ['variance', 'var']:
            # High variance indicates diverse, important features
            if isinstance(layer, nn.Conv2d):
                weight_reshaped = layer.weight.data.view(layer.out_channels, -1)
                importance = torch.var(weight_reshaped, dim=1)
            else:
                importance = torch.var(layer.weight.data, dim=1)
        
        elif method in ['orthogonality', 'orthogonal', 'independence']:
            # Custom method: combines feature independence with sparsity
            # Channels that are both unique and sparse are most important
            
            if isinstance(layer, nn.Conv2d):
                weight_reshaped = layer.weight.data.view(layer.out_channels, -1)
            else:
                weight_reshaped = layer.weight.data
            
            # Measure how different each channel is from others
            weight_normalized = torch.nn.functional.normalize(weight_reshaped, p=2, dim=1)
            similarity_matrix = torch.abs(weight_normalized @ weight_normalized.T)
            similarity_matrix.fill_diagonal_(0)
            avg_similarity = similarity_matrix.mean(dim=1)
            orthogonality_score = 1.0 - avg_similarity
            
            # Combine with L1 norm for sparsity awareness
            l1_score = torch.sum(torch.abs(weight_reshaped), dim=1)
            
            # Normalize both to [0, 1]
            orthogonality_norm = (orthogonality_score - orthogonality_score.min()) / (orthogonality_score.max() - orthogonality_score.min() + 1e-10)
            l1_norm = (l1_score - l1_score.min()) / (l1_score.max() - l1_score.min() + 1e-10)
            
            # Geometric mean ensures both criteria matter
            importance = torch.sqrt((orthogonality_norm + 0.1) * (l1_norm + 0.1))
        
        else:
            raise ValueError(f"Unknown importance method: {method}. Use 'l1', 'l2', 'variance', 'orthogonality', or 'gradient'")
        
        return importance
    
    def _calculate_activation_importance(self, layer: nn.Module, data_loader) -> torch.Tensor:
        """Calculate importance based on how much each channel activates on real data."""
        if not isinstance(layer, (nn.Conv2d, nn.Linear)):
            raise ValueError("Layer must be Conv2d or Linear")
        
        # Register hook to capture activations
        activations = []
        
        def hook_fn(module, input, output):
            activations.append(output.detach())
        
        hook = layer.register_forward_hook(hook_fn)
        
        self.model.eval()
        num_batches = min(10, len(data_loader))
        
        with torch.no_grad():
            for i, (inputs, _) in enumerate(data_loader):
                if i >= num_batches:
                    break
                inputs = inputs.to(self.device)
                _ = self.model(inputs)
        
        hook.remove()
        
        if len(activations) == 0:
            print("Warning: No activations captured, falling back to L2")
            return self.analyze_layer_importance(layer, 'l2')
        
        all_activations = torch.cat(activations, dim=0)
        
        if isinstance(layer, nn.Conv2d):
            importance = torch.mean(torch.abs(all_activations), dim=(0, 2, 3))
        else:
            importance = torch.mean(torch.abs(all_activations), dim=0)
        
        return importance
    
    def get_prunable_layers(self) -> List[Tuple[str, nn.Module]]:
        """Get layers that can be pruned."""
        prunable_layers = []
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if 'fc' not in name.lower() or 'classifier' not in name.lower():
                    prunable_layers.append((name, module))
        
        return prunable_layers
    
    def prune_channels(self, pruning_ratio: float = 0.5, method: str = 'magnitude') -> Dict:
        """Perform channel-wise pruning on the model."""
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
                
                importance = self.analyze_layer_importance(layer, method)
                _, indices_to_prune = torch.topk(importance, channels_to_prune, largest=False)
                
                keep_mask = torch.ones(original_channels, dtype=torch.bool)
                keep_mask[indices_to_prune] = False
                keep_indices = torch.where(keep_mask)[0]
                
                new_weight = layer.weight.data[keep_indices]
                if layer.bias is not None:
                    new_bias = layer.bias.data[keep_indices]
                else:
                    new_bias = None
                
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