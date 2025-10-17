"""
Channel-wise pruning implementation.
Author: Lawrencia Agbovi
Purpose: Specialized channel pru            # Update corresponding BatchNorm layer
            bn_layer = self._find_corresponding_bn(conv_name)
            if bn_layer is not None:
                self._update_bn_layer(bn_layer, keep_indices)or convolutional layers.
"""

import torch
import torch.nn as nn
from .structured_pruner import StructuredPruner
from typing import Dict, List, Tuple


class ChannelPruner(StructuredPruner):
    """
    Specialized pruner for channel-wise pruning of convolutional networks.
    """
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize channel pruner.
        
        Args:
            model (nn.Module): Model to prune
            device (str): Device for computation
        """
        super().__init__(model, device)
        self.conv_layers = self._get_conv_layers()
        self.fc_layers = self._get_fc_layers()
        
        print(f"ChannelPruner initialized")
        print(f"   Found {len(self.conv_layers)} convolutional layers")
    
    def _get_conv_layers(self) -> List[Tuple[str, nn.Conv2d]]:
        """Get all convolutional layers in the model."""
        conv_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append((name, module))
        return conv_layers
        
    def _get_fc_layers(self) -> List[Tuple[str, nn.Linear]]:
        """Get all fully connected layers in the model."""
        fc_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                fc_layers.append((name, module))
        return fc_layers
    
    def prune_by_magnitude(self, pruning_ratio: float = 0.5, layer_wise: bool = True) -> Dict:
        """
        Prune channels based on weight magnitude.
        
        Args:
            pruning_ratio (float): Fraction of channels to prune
            layer_wise (bool): If True, prune each layer independently
            
        Returns:
            dict: Pruning results
        """
        print(f"\nMagnitude-based channel pruning")
        print(f"   Pruning ratio: {pruning_ratio:.1%}")
        print(f"   ResNet block-aware pruning: True")
        
        # Use ResNet-aware block pruning for better architecture compatibility
        return self._prune_resnet_blocks(pruning_ratio)
    
    def _prune_layer_wise(self, pruning_ratio: float) -> Dict:
        """Prune each layer independently."""
        results = {
            'method': 'magnitude_layer_wise',
            'pruning_ratio': pruning_ratio,
            'layers_pruned': {},
            'channels_before': 0,
            'channels_after': 0
        }
        
        for layer_name, conv_layer in self.conv_layers:
            # Skip layers that are too small
            if conv_layer.out_channels <= 4:
                continue
                
            original_channels = conv_layer.out_channels
            channels_to_prune = max(1, int(original_channels * pruning_ratio))
            
            # Calculate channel importance (L2 norm of filters)
            filter_norms = torch.norm(conv_layer.weight.data.view(conv_layer.out_channels, -1), dim=1)
            
            # Get indices of least important channels
            _, prune_indices = torch.topk(filter_norms, channels_to_prune, largest=False)
            
            # Create keep mask
            keep_mask = torch.ones(original_channels, dtype=torch.bool)
            keep_mask[prune_indices] = False
            keep_indices = torch.where(keep_mask)[0]
            
            # Update layer
            self._update_conv_layer(conv_layer, keep_indices)
            
            # Find and update corresponding BatchNorm layer  
            bn_layer = self._find_corresponding_bn(layer_name)
            print(f"     - Searching for BatchNorm for {layer_name}: {'Found' if bn_layer else 'Not found'}")
            if bn_layer is not None:
                self._update_bn_layer(bn_layer, keep_indices)
                print(f"     + Updated BatchNorm layer")
            
            # Update subsequent layers that use this layer's output as input
            subsequent_layers = self._find_subsequent_layers(layer_name)
            for next_name, next_layer in subsequent_layers:
                if next_name == 'fc':
                    # Update fully connected layer input features
                    print(f"     + Updating FC layer input: {next_layer.in_features} → {len(keep_indices)}")
                    new_weight = next_layer.weight.data[:, keep_indices]
                    next_layer.weight = nn.Parameter(new_weight)
                    next_layer.in_features = len(keep_indices)
                else:
                    # Update conv layer input channels
                    print(f"     + Updating {next_name} input: {next_layer.in_channels} → {len(keep_indices)}")
                    self._update_conv_input_channels(next_layer, keep_indices)
            
            results['layers_pruned'][layer_name] = {
                'original_channels': original_channels,
                'pruned_channels': len(keep_indices),
                'removed_channels': channels_to_prune
            }
            
            results['channels_before'] += original_channels
            results['channels_after'] += len(keep_indices)
            
            print(f"   {layer_name}: {original_channels} → {len(keep_indices)} channels")
        
        return self._finalize_results(results)
    
    def _prune_resnet_blocks(self, pruning_ratio: float) -> Dict:
        """Prune ResNet blocks in a coordinated manner to handle residual connections."""
        # Initialize tracking for updated layers
        self._updated_layers = set()
        self._updated_input_layers = set()
        
        results = {
            'method': 'magnitude_resnet_blocks',
            'pruning_ratio': pruning_ratio,
            'layers_pruned': {},
            'channels_before': 0,
            'channels_after': 0
        }
        
        # Define ResNet18 block structure
        resnet_blocks = {
            'stem': ['conv1'],
            'layer1': ['layer1.0.conv1', 'layer1.0.conv2', 'layer1.1.conv1', 'layer1.1.conv2'],
            'layer2': ['layer2.0.conv1', 'layer2.0.conv2', 'layer2.0.downsample.0', 'layer2.1.conv1', 'layer2.1.conv2'],
            'layer3': ['layer3.0.conv1', 'layer3.0.conv2', 'layer3.0.downsample.0', 'layer3.1.conv1', 'layer3.1.conv2'],
            'layer4': ['layer4.0.conv1', 'layer4.0.conv2', 'layer4.0.downsample.0', 'layer4.1.conv1', 'layer4.1.conv2']
        }
        
        # Track pruning decisions across blocks
        previous_block_keep_indices = None
        
        # Process each block
        for block_name, layer_names in resnet_blocks.items():
            print(f"\n   Processing {block_name} block:")
            
            # Update first layer input channels based on previous block's output
            if previous_block_keep_indices is not None and block_name != 'stem':
                first_layer_name = layer_names[0]
                # Skip if already updated
                if first_layer_name not in self._updated_input_layers:
                    for conv_name, conv_layer in self.conv_layers:
                        if conv_name == first_layer_name:
                            print(f"     Updating {conv_name} input channels: {conv_layer.in_channels} → {len(previous_block_keep_indices)}")
                            self._update_conv_input_channels(conv_layer, previous_block_keep_indices)
                            self._updated_input_layers.add(first_layer_name)
                            break
                
                # Also update downsample layer input if it exists in this block
                downsample_layer_name = f"{layer_names[0].split('.')[0]}.{layer_names[0].split('.')[1]}.downsample.0"
                if downsample_layer_name not in self._updated_input_layers:
                    for conv_name, conv_layer in self.conv_layers:
                        if conv_name == downsample_layer_name:
                            print(f"     Updating {conv_name} input channels: {conv_layer.in_channels} → {len(previous_block_keep_indices)}")
                            self._update_conv_input_channels(conv_layer, previous_block_keep_indices)
                            self._updated_input_layers.add(downsample_layer_name)
                            break
            
            # Find the representative layer for pruning decisions (first conv in block)
            representative_layer = None
            representative_name = None
            
            for layer_name in layer_names:
                for conv_name, conv_layer in self.conv_layers:
                    if conv_name == layer_name:
                        if representative_layer is None:
                            representative_layer = conv_layer
                            representative_name = layer_name
                        break
            
            if representative_layer is None:
                continue
                
            # Calculate pruning for the representative layer
            original_channels = representative_layer.out_channels
            if original_channels <= 4:  # Skip very small layers
                continue
                
            channels_to_prune = max(1, int(original_channels * pruning_ratio))
            
            # Calculate channel importance (L2 norm of filters)
            filter_norms = torch.norm(representative_layer.weight.data.view(representative_layer.out_channels, -1), dim=1)
            
            # Get indices of least important channels
            _, prune_indices = torch.topk(filter_norms, channels_to_prune, largest=False)
            
            # Create keep mask
            keep_mask = torch.ones(original_channels, dtype=torch.bool)
            keep_mask[prune_indices] = False
            keep_indices = torch.where(keep_mask)[0]
            
            print(f"     Representative layer {representative_name}: {original_channels} → {len(keep_indices)} channels")
            
            # Apply the same pruning to all layers in the block
            for layer_name in layer_names:
                for conv_name, conv_layer in self.conv_layers:
                    if conv_name == layer_name:
                        # Only prune output channels if they match the representative layer
                        if conv_layer.out_channels == original_channels:
                            print(f"     Pruning {conv_name}: {conv_layer.out_channels} → {len(keep_indices)} channels")
                            print(f"       Current weight shape: {conv_layer.weight.shape}")
                            
                            # Store current input channels in case they were already updated
                            current_input_channels = conv_layer.in_channels
                            print(f"       Current input channels: {current_input_channels}")
                            
                            # Update conv layer (this will reset input channels to original)
                            self._update_conv_layer(conv_layer, keep_indices)
                            print(f"       After output pruning shape: {conv_layer.weight.shape}")
                            
                            # Check if input channels were modified by inter-block updates
                            if current_input_channels < conv_layer.weight.shape[1]:
                                print(f"       Restoring input channels: {conv_layer.weight.shape[1]} → {current_input_channels}")
                                # Re-slice input channels to maintain previous updates
                                input_keep_indices = torch.arange(current_input_channels)
                                new_weight = conv_layer.weight.data[:, input_keep_indices, :, :]
                                conv_layer.weight = nn.Parameter(new_weight)
                                conv_layer.in_channels = current_input_channels
                                print(f"       Final weight shape: {conv_layer.weight.shape}")
                            
                            # Update corresponding BatchNorm layer
                            bn_layer = self._find_corresponding_bn(conv_name)
                            if bn_layer is not None:
                                self._update_bn_layer(bn_layer, keep_indices)
                            
                            # For BasicBlock structure: if this is conv1, update conv2 input channels
                            if 'conv1' in conv_name:
                                conv2_name = conv_name.replace('conv1', 'conv2')
                                for c_name, c_layer in self.conv_layers:
                                    if c_name == conv2_name:
                                        print(f"       Updating {conv2_name} input: {c_layer.in_channels} → {len(keep_indices)}")
                                        self._update_conv_input_channels(c_layer, keep_indices)
                                        break
                            
                            # For BasicBlock structure: if this is conv2, update next block's conv1 input
                            if 'conv2' in conv_name:
                                # Find next BasicBlock conv1 in same layer group
                                parts = conv_name.split('.')
                                if len(parts) >= 3 and parts[2] == 'conv2':
                                    layer_group = parts[0]  # e.g., 'layer1'
                                    block_num = int(parts[1])  # e.g., 0
                                    next_block_num = block_num + 1
                                    next_conv1_name = f"{layer_group}.{next_block_num}.conv1"
                                    
                                    # Check if next block exists and update it
                                    for c_name, c_layer in self.conv_layers:
                                        if c_name == next_conv1_name:
                                            print(f"       Updating next block {next_conv1_name} input: {c_layer.in_channels} → {len(keep_indices)}")
                                            self._update_conv_input_channels(c_layer, keep_indices)
                                            self._updated_input_layers.add(next_conv1_name)
                                            break
                            
                            results['layers_pruned'][conv_name] = {
                                'original_channels': original_channels,
                                'pruned_channels': len(keep_indices),
                                'removed_channels': channels_to_prune
                            }
                            
                            results['channels_before'] += original_channels
                            results['channels_after'] += len(keep_indices)
                        else:
                            print(f"     Skipping {conv_name}: channel mismatch ({conv_layer.out_channels} vs {original_channels})")
                        break
            
            # Save keep_indices for next block (use the representative layer's indices)
            if representative_layer is not None:
                previous_block_keep_indices = keep_indices
        
        # Update final fully connected layer to match the last convolutional layer's output
        if previous_block_keep_indices is not None and self.fc_layers:
            fc_name, fc_layer = self.fc_layers[0]  # Assuming first FC layer follows conv layers
            new_in_features = len(previous_block_keep_indices)
            print(f"\n   Updating FC layer {fc_name}: {fc_layer.in_features} → {new_in_features} input features")
            
            # Create new FC layer with updated input size
            new_fc = nn.Linear(new_in_features, fc_layer.out_features, bias=fc_layer.bias is not None)
            
            # Copy relevant weights and bias
            with torch.no_grad():
                # Take the weights corresponding to the kept channels
                new_fc.weight.data = fc_layer.weight.data[:, :new_in_features]
                if fc_layer.bias is not None:
                    new_fc.bias.data = fc_layer.bias.data
            
            # Replace the FC layer in the model
            module_path = fc_name.split('.')
            parent = self.model
            for part in module_path[:-1]:
                parent = getattr(parent, part)
            setattr(parent, module_path[-1], new_fc)
        
        return self._finalize_results(results)
    
    def _prune_global(self, pruning_ratio: float) -> Dict:
        """Prune channels globally across all layers."""
        # Collect all filter norms across layers
        all_norms = []
        layer_info = []
        
        for layer_name, conv_layer in self.conv_layers:
            if conv_layer.out_channels <= 4:
                continue
                
            filter_norms = torch.norm(conv_layer.weight.data.view(conv_layer.out_channels, -1), dim=1)
            layer_info.append((layer_name, conv_layer, filter_norms))
            all_norms.extend(filter_norms.tolist())
        
        # Calculate global threshold
        all_norms = torch.tensor(all_norms)
        total_channels = len(all_norms)
        channels_to_prune = int(total_channels * pruning_ratio)
        threshold = torch.topk(all_norms, channels_to_prune, largest=False)[0][-1]
        
        print(f"   Global pruning threshold: {threshold:.4f}")
        
        results = {
            'method': 'magnitude_global',
            'pruning_ratio': pruning_ratio,
            'threshold': threshold.item(),
            'layers_pruned': {},
            'channels_before': 0,
            'channels_after': 0
        }
        
        # Prune each layer based on global threshold
        for layer_name, conv_layer, filter_norms in layer_info:
            keep_mask = filter_norms > threshold
            
            # Ensure we keep at least 2 channels
            if keep_mask.sum() < 2:
                keep_mask = torch.zeros_like(keep_mask, dtype=torch.bool)
                keep_mask[:2] = True
            
            keep_indices = torch.where(keep_mask)[0]
            original_channels = conv_layer.out_channels
            
            # Update conv layer
            self._update_conv_layer(conv_layer, keep_indices)
            
            # Find and update corresponding BatchNorm layer  
            bn_layer = self._find_corresponding_bn(layer_name)
            print(f"     - Searching for BatchNorm for {layer_name}: {'Found' if bn_layer else 'Not found'}")
            if bn_layer is not None:
                self._update_bn_layer(bn_layer, keep_indices)
                print(f"     + Updated BatchNorm layer")
            
            results['layers_pruned'][layer_name] = {
                'original_channels': original_channels,
                'pruned_channels': len(keep_indices),
                'removed_channels': original_channels - len(keep_indices)
            }
            
            results['channels_before'] += original_channels
            results['channels_after'] += len(keep_indices)
            
            print(f"   {layer_name}: {original_channels} → {len(keep_indices)} channels")
        
        return self._finalize_results(results)
    
    def _update_conv_layer(self, conv_layer: nn.Conv2d, keep_indices: torch.Tensor):
        """Update a convolutional layer with pruned channels."""
        # Update weights (output channels)
        new_weight = conv_layer.weight.data[keep_indices]
        conv_layer.weight = nn.Parameter(new_weight)
        
        # Update bias if present
        if conv_layer.bias is not None:
            new_bias = conv_layer.bias.data[keep_indices]
            conv_layer.bias = nn.Parameter(new_bias)
        
        # Update layer dimensions
        conv_layer.out_channels = len(keep_indices)
    
    def _update_conv_input_channels(self, conv_layer: nn.Conv2d, keep_indices: torch.Tensor):
        """Update input channels of a convolutional layer."""
        # Validate indices to prevent out of bounds errors
        if keep_indices.max() >= conv_layer.in_channels:
            print(f"         ERROR: Index {keep_indices.max()} out of bounds for {conv_layer.in_channels} input channels")
            return
        
        # Update weights (input channels) - Conv2d shape: [out_channels, in_channels, height, width]
        # We need to slice dimension 1 (input channels) with all spatial dimensions
        new_weight = conv_layer.weight.data[:, keep_indices, :, :]
        conv_layer.weight = nn.Parameter(new_weight)
        
        # Update bias if present (bias doesn't change with input channel pruning)
        # Bias shape: [out_channels] - no change needed
        
        # Update layer dimensions
        conv_layer.in_channels = len(keep_indices)
    
    def _update_bn_layer(self, bn_layer: nn.BatchNorm2d, keep_indices: torch.Tensor):
        """Update a batch normalization layer with pruned channels."""
        if bn_layer is None:
            return
            
        # Update all BatchNorm parameters
        bn_layer.weight = nn.Parameter(bn_layer.weight.data[keep_indices])
        bn_layer.bias = nn.Parameter(bn_layer.bias.data[keep_indices])
        bn_layer.running_mean = bn_layer.running_mean[keep_indices]
        bn_layer.running_var = bn_layer.running_var[keep_indices]
        bn_layer.num_features = len(keep_indices)
    
    def _update_dependent_input_channels(self, pruned_layer_name: str, keep_indices: torch.Tensor):
        """Update input channels of layers that depend on the pruned layer's output."""
        # Track which layers we've already updated to avoid duplicates
        if not hasattr(self, '_updated_input_layers'):
            self._updated_input_layers = set()
            
        # Define simple dependencies for ResNet18
        dependencies = {
            'conv1': ['layer1.0.conv1'],
            'layer1.0.conv2': ['layer1.1.conv1'],
            'layer1.1.conv2': ['layer2.0.conv1'],
            'layer2.0.conv2': ['layer2.1.conv1'],
            'layer2.1.conv2': ['layer3.0.conv1'],
            'layer3.0.conv2': ['layer3.1.conv1'],
            'layer3.1.conv2': ['layer4.0.conv1'],
            'layer4.0.conv2': ['layer4.1.conv1'],
            'layer4.1.conv2': ['fc']  # Final layer
        }
        
        if pruned_layer_name in dependencies:
            for dependent_layer_name in dependencies[pruned_layer_name]:
                # Skip if we've already updated this layer's input channels
                if dependent_layer_name in self._updated_input_layers:
                    print(f"       Skipping {dependent_layer_name}: input channels already updated")
                    continue
                    
                if dependent_layer_name == 'fc':
                    # Update fully connected layer
                    fc_layer = self.model.fc
                    print(f"       Updating FC input: {fc_layer.in_features} → {len(keep_indices)}")
                    if keep_indices.max() < fc_layer.in_features:
                        new_weight = fc_layer.weight.data[:, keep_indices]
                        fc_layer.weight = nn.Parameter(new_weight)
                        fc_layer.in_features = len(keep_indices)
                        self._updated_input_layers.add(dependent_layer_name)
                    else:
                        print(f"       ERROR: FC update indices out of bounds")
                else:
                    # Find and update conv layer input channels
                    for conv_name, conv_layer in self.conv_layers:
                        if conv_name == dependent_layer_name:
                            print(f"       Updating {conv_name} input: {conv_layer.in_channels} → {len(keep_indices)}")
                            self._update_conv_input_channels(conv_layer, keep_indices)
                            self._updated_input_layers.add(dependent_layer_name)
                            break

    def _find_corresponding_bn(self, conv_layer_name):
        """Find corresponding BatchNorm layer for a given conv layer"""
        # Extract the path components
        parts = conv_layer_name.split('.')
        
        # Common patterns in ResNet architectures
        if 'conv1' in conv_layer_name:
            # First conv layer -> bn1 
            bn_name = conv_layer_name.replace('conv1', 'bn1')
        elif 'conv2' in conv_layer_name:
            # Second conv layer -> bn2
            bn_name = conv_layer_name.replace('conv2', 'bn2')
        elif 'downsample.0' in conv_layer_name:
            # Downsample conv -> downsample bn
            bn_name = conv_layer_name.replace('downsample.0', 'downsample.1')
        else:
            return None
            
        # Check if this BatchNorm layer exists
        try:
            bn_layer = self.model
            for part in bn_name.split('.'):
                if part.isdigit():
                    bn_layer = bn_layer[int(part)]
                else:
                    bn_layer = getattr(bn_layer, part)
            return bn_layer
        except (AttributeError, IndexError, KeyError):
            return None
    
    def _find_subsequent_layers(self, layer_name: str):
        """Find layers that use the output of the given layer as input."""
        subsequent_layers = []
        
        # Define the dependency graph for ResNet18
        dependencies = {
            'conv1': ['layer1.0.conv1'],
            'layer1.0.conv1': ['layer1.0.conv2'],
            'layer1.0.conv2': ['layer1.1.conv1'],  # residual path
            'layer1.1.conv1': ['layer1.1.conv2'],
            'layer1.1.conv2': ['layer2.0.conv1'],  # next layer group
            'layer2.0.conv1': ['layer2.0.conv2'],
            'layer2.0.conv2': ['layer2.1.conv1'],  # residual path
            'layer2.0.downsample.0': ['layer2.1.conv1'],  # skip connection
            'layer2.1.conv1': ['layer2.1.conv2'],
            'layer2.1.conv2': ['layer3.0.conv1'],  # next layer group
            'layer3.0.conv1': ['layer3.0.conv2'],
            'layer3.0.conv2': ['layer3.1.conv1'],  # residual path
            'layer3.0.downsample.0': ['layer3.1.conv1'],  # skip connection
            'layer3.1.conv1': ['layer3.1.conv2'],
            'layer3.1.conv2': ['layer4.0.conv1'],  # next layer group
            'layer4.0.conv1': ['layer4.0.conv2'],
            'layer4.0.conv2': ['layer4.1.conv1'],  # residual path
            'layer4.0.downsample.0': ['layer4.1.conv1'],  # skip connection
            'layer4.1.conv1': ['layer4.1.conv2'],
            'layer4.1.conv2': ['fc'],  # final layer
        }
        
        if layer_name in dependencies:
            for next_layer_name in dependencies[layer_name]:
                # Find the actual layer
                if next_layer_name == 'fc':
                    # Special case for fully connected layer
                    subsequent_layers.append(('fc', self.model.fc))
                else:
                    # Find conv layer
                    for conv_name, conv_layer in self.conv_layers:
                        if conv_name == next_layer_name:
                            subsequent_layers.append((conv_name, conv_layer))
                            break
        
        return subsequent_layers
    
    def _finalize_results(self, results: Dict) -> Dict:
        """Add final statistics to pruning results."""
        # Calculate model statistics
        params_after = sum(p.numel() for p in self.model.parameters())
        size_after_mb = params_after * 4 / (1024 ** 2)
        
        results.update({
            'params_before': self.original_params,
            'params_after': params_after,
            'compression_ratio': self.original_params / params_after,
            'size_before_mb': self.original_size_mb,
            'size_after_mb': size_after_mb,
            'size_reduction': (self.original_size_mb - size_after_mb) / self.original_size_mb
        })
        
        # Add to history
        self.pruning_history.append(results)
        
        print(f"\nChannel Pruning Results:")
        print(f"   Channels: {results['channels_before']} → {results['channels_after']}")
        print(f"   Parameters: {self.original_params:,} → {params_after:,}")
        print(f"   Compression: {results['compression_ratio']:.2f}x")
        print(f"   Size reduction: {results['size_reduction']:.1%}")
        
        return results
    
    def fine_tune_setup(self, learning_rate: float = 0.001) -> torch.optim.Optimizer:
        """
        Setup optimizer for fine-tuning after pruning.
        
        Args:
            learning_rate (float): Learning rate for fine-tuning
            
        Returns:
            torch.optim.Optimizer: Configured optimizer
        """
        # Use smaller learning rate for fine-tuning
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        
        print(f"Fine-tuning setup complete")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Optimizer: Adam")
        
        return optimizer


if __name__ == "__main__":
    # Test channel pruning
    print("Testing Channel Pruning...")
    print("=" * 50)
    
    # Create test ResNet-like model
    class TestBlock(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            
        def forward(self, x):
            return self.conv2(self.conv1(x))
    
    test_model = nn.Sequential(
        nn.Conv2d(3, 64, 7, stride=2, padding=3),
        TestBlock(64, 64),
        TestBlock(64, 128),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 10)
    )
    
    # Test channel pruning
    pruner = ChannelPruner(test_model)
    results = pruner.prune_by_magnitude(pruning_ratio=0.3, layer_wise=True)
    
    print(f"\nChannel pruning test completed!")
    print(f"Achieved {results['compression_ratio']:.2f}x compression")