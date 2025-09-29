"""
Custom ResNet18 implementation for neural network pruning project.
Purpose: Define custom CNN architectures for CIFAR-10 classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional


class BasicBlock(nn.Module):
    """
    Basic ResNet block with 2 convolutional layers and residual (skip) connection.
    This is the fundamental building block of ResNet18.
    
    Architecture:
        x -> Conv2d(3x3) -> BatchNorm2d -> ReLU -> Conv2d(3x3) -> BatchNorm2d -> (+) -> ReLU
        |                                                                        ^
        |-> [Optional Downsample] ------------------------------------------------|
    """
    expansion = 1  # BasicBlock doesn't expand the number of channels
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: nn.Module = None):
        """
        Initialize a BasicBlock.
        
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            stride (int): Stride for the first convolution (default: 1)
            downsample (nn.Module): Downsample layer for residual connection when dimensions don't match
        """
        super(BasicBlock, self).__init__()
        
        # First 3x3 convolution with specified stride
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, 
                              padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Second 3x3 convolution (always stride=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1,
                              padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # ReLU activation
        self.relu = nn.ReLU(inplace=True)
        
        # Downsample for skip connection (when input and output dimensions differ)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through BasicBlock with residual connection.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Output tensor after residual connection
        """
        # Store identity for skip connection
        identity = x
        
        # First convolution block: Conv -> BN -> ReLU
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # Second convolution block: Conv -> BN
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Apply downsampling to identity if dimensions don't match
        if self.downsample is not None:
            identity = self.downsample(x)
        
        # Add residual (skip) connection
        out += identity
        
        # Final ReLU activation
        out = self.relu(out)
        
        return out


class ResNet18CIFAR10(nn.Module):
    """
    Custom ResNet18 implementation from scratch for CIFAR-10 classification.
    
    Architecture follows the original ResNet paper with modifications for CIFAR-10:
    - Initial conv layer: 7x7 conv, stride 2, padding 3
    - MaxPool: 3x3, stride 2, padding 1
    - Layer 1: 2 BasicBlocks, 64 channels, stride 1
    - Layer 2: 2 BasicBlocks, 128 channels, stride 2
    - Layer 3: 2 BasicBlocks, 256 channels, stride 2
    - Layer 4: 2 BasicBlocks, 512 channels, stride 2
    - AdaptiveAvgPool2d: (1, 1)
    - FC layer: 512 -> num_classes
    """
    
    def __init__(self, pretrained: bool = False, num_classes: int = 10):
        """
        Initialize custom ResNet18 for CIFAR-10.
        
        Args:
            pretrained (bool): Ignored (no pretrained weights for custom implementation)
            num_classes (int): Number of output classes (10 for CIFAR-10)
        """
        super(ResNet18CIFAR10, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = False  # Custom implementation has no pretrained weights
        self.in_channels = 64
        
        # Initial convolutional layer
        # Standard ResNet uses 7x7 conv with stride 2, but we'll use 3x3 for CIFAR-10
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers (each contains multiple BasicBlocks)
        # ResNet18 configuration: [2, 2, 2, 2] blocks per layer
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)   # 64 channels, 2 blocks
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)  # 128 channels, 2 blocks
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)  # 256 channels, 2 blocks
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)  # 512 channels, 2 blocks
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)
        
        # Initialize weights using He initialization
        self._initialize_weights()
    
    def _make_layer(self, block: nn.Module, channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        """
        Create a ResNet layer containing multiple BasicBlocks.
        
        Args:
            block (nn.Module): Block class (BasicBlock)
            channels (int): Number of output channels for this layer
            num_blocks (int): Number of blocks in this layer
            stride (int): Stride for the first block (subsequent blocks use stride=1)
            
        Returns:
            nn.Sequential: Sequential container with all blocks in this layer
        """
        downsample = None
        
        # Create downsampling layer if needed (when stride != 1 or channels change)
        if stride != 1 or self.in_channels != channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, channels * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels * block.expansion),
            )
        
        layers = []
        
        # First block (may have stride > 1 and downsampling)
        layers.append(block(self.in_channels, channels, stride, downsample))
        
        # Update input channels for subsequent blocks
        self.in_channels = channels * block.expansion
        
        # Add remaining blocks (all have stride=1, no downsampling)
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, channels))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize network weights using He initialization (optimal for ReLU networks)."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                # He initialization for convolutional layers
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                # Initialize batch norm weights to 1, bias to 0
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                # Normal initialization for linear layers
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ResNet18.
        
        Data flow:
        Input(3x224x224) -> Conv1(64x112x112) -> MaxPool(64x56x56) -> 
        Layer1(64x56x56) -> Layer2(128x28x28) -> Layer3(256x14x14) -> 
        Layer4(512x7x7) -> AvgPool(512x1x1) -> FC(num_classes)
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        # Initial convolution and pooling
        x = self.conv1(x)      # (N, 64, 112, 112)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)    # (N, 64, 56, 56)
        
        # ResNet layers with BasicBlocks
        x = self.layer1(x)     # (N, 64, 56, 56)
        x = self.layer2(x)     # (N, 128, 28, 28)
        x = self.layer3(x)     # (N, 256, 14, 14)
        x = self.layer4(x)     # (N, 512, 7, 7)
        
        # Global average pooling and classification
        x = self.avgpool(x)    # (N, 512, 1, 1)
        x = torch.flatten(x, 1)  # (N, 512)
        x = self.fc(x)         # (N, num_classes)
        
        return x
    
    def get_feature_extractor(self) -> nn.Module:
        """
        Get the feature extraction layers (everything except the classifier).
        
        Returns:
            nn.Module: Feature extractor module
        """
        return nn.Sequential(
            self.conv1, self.bn1, self.relu, self.maxpool,
            self.layer1, self.layer2, self.layer3, self.layer4,
            self.avgpool
        )
    
    def get_classifier(self) -> nn.Module:
        """
        Get the classifier layer.
        
        Returns:
            nn.Module: Classifier module (fully connected layer)
        """
        return self.fc
    
    def freeze_feature_extractor(self):
        """Freeze the feature extractor layers (for fine-tuning)."""
        for param in self.get_feature_extractor().parameters():
            param.requires_grad = False
        print("✓ Feature extractor frozen")
    
    def unfreeze_feature_extractor(self):
        """Unfreeze the feature extractor layers."""
        for param in self.get_feature_extractor().parameters():
            param.requires_grad = True
        print("✓ Feature extractor unfrozen")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information.
        
        Returns:
            dict: Model information including parameters, size, etc.
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': 'Custom-ResNet18-CIFAR10',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),  # Assuming 32-bit floats
            'num_classes': self.num_classes,
            'pretrained': self.pretrained,
            'input_shape': (3, 224, 224)
        }


class MobileNetV2CIFAR10(nn.Module):
    """
    Placeholder for MobileNetV2 - focus on custom ResNet18 for now.
    Can be implemented later using torchvision.models if needed.
    """
    
    def __init__(self, pretrained: bool = False, num_classes: int = 10):
        """Initialize MobileNetV2 placeholder."""
        super(MobileNetV2CIFAR10, self).__init__()
        self.num_classes = num_classes
        self.pretrained = False
        
        # Simple placeholder - just a basic CNN for now
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(32, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': 'MobileNetV2-CIFAR10-Placeholder',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'num_classes': self.num_classes,
            'pretrained': self.pretrained,
            'input_shape': (3, 224, 224)
        }


def create_model(model_name: str = 'resnet18', 
                pretrained: bool = False, 
                num_classes: int = 10) -> nn.Module:
    """
    Factory function to create different model architectures.
    
    Args:
        model_name (str): Name of the model ('resnet18', 'mobilenet_v2')
        pretrained (bool): Ignored for custom implementations (default: False)
        num_classes (int): Number of output classes
        
    Returns:
        nn.Module: The created model
        
    Raises:
        ValueError: If model_name is not supported
    """
    model_name = model_name.lower()
    
    if model_name == 'resnet18':
        # Use custom ResNet18 implementation
        return ResNet18CIFAR10(pretrained=False, num_classes=num_classes)
    elif model_name == 'mobilenet_v2':
        return MobileNetV2CIFAR10(pretrained=False, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}. "
                        f"Supported models: ['resnet18', 'mobilenet_v2']")


def print_model_summary(model: nn.Module, device: str = 'cpu'):
    """
    Print a comprehensive summary of the model.
    
    Args:
        model (nn.Module): The model to summarize
        device (str): Device to move the model to
    """
    model = model.to(device)
    
    # Get model info
    if hasattr(model, 'get_model_info'):
        info = model.get_model_info()
        
        print("Model Summary")
        print("=" * 50)
        print(f"Model Name: {info['model_name']}")
        print(f"Total Parameters: {info['total_parameters']:,}")
        print(f"Trainable Parameters: {info['trainable_parameters']:,}")
        print(f"Non-trainable Parameters: {info['non_trainable_parameters']:,}")
        print(f"Model Size: {info['model_size_mb']:.2f} MB")
        print(f"Number of Classes: {info['num_classes']}")
        print(f"Pretrained: {info['pretrained']}")
        print(f"Input Shape: {info['input_shape']}")
        print("=" * 50)
    else:
        # Fallback for models without get_model_info method
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print("Model Summary")
        print("=" * 50)
        print(f"Total Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Model Size: {total_params * 4 / (1024 ** 2):.2f} MB")
        print("=" * 50)


def save_model(model: nn.Module, 
               filepath: str, 
               optimizer: Optional[torch.optim.Optimizer] = None,
               epoch: Optional[int] = None,
               loss: Optional[float] = None,
               accuracy: Optional[float] = None,
               additional_info: Optional[Dict[str, Any]] = None):
    """
    Save model checkpoint with comprehensive information.
    
    Args:
        model (nn.Module): The model to save
        filepath (str): Path to save the model
        optimizer (torch.optim.Optimizer, optional): Optimizer state
        epoch (int, optional): Current epoch
        loss (float, optional): Current loss
        accuracy (float, optional): Current accuracy
        additional_info (dict, optional): Additional information to save
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_info': model.get_model_info() if hasattr(model, 'get_model_info') else None,
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if loss is not None:
        checkpoint['loss'] = loss
    
    if accuracy is not None:
        checkpoint['accuracy'] = accuracy
    
    if additional_info is not None:
        checkpoint.update(additional_info)
    
    torch.save(checkpoint, filepath)
    print(f"✓ Model saved to {filepath}")


def load_model(model_class: type, 
               filepath: str, 
               device: str = 'cpu',
               **model_kwargs) -> nn.Module:
    """
    Load model from checkpoint.
    
    Args:
        model_class (type): Class of the model to load
        filepath (str): Path to the saved model
        device (str): Device to load the model on
        **model_kwargs: Additional arguments for model initialization
        
    Returns:
        nn.Module: Loaded model
    """
    checkpoint = torch.load(filepath, map_location=device)
    
    # Create model instance
    model = model_class(**model_kwargs)
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"✓ Model loaded from {filepath}")
    
    # Print additional info if available
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'accuracy' in checkpoint:
        print(f"  Accuracy: {checkpoint['accuracy']:.2f}%")
    if 'loss' in checkpoint:
        print(f"  Loss: {checkpoint['loss']:.4f}")
    
    return model


if __name__ == "__main__":
    # Test the model creation and functionality
    print("Testing Model Creation...")
    print("=" * 50)
    
    try:
        # Test ResNet18
        print("\n1. Testing ResNet18...")
        resnet_model = create_model('resnet18', pretrained=True, num_classes=10)
        print_model_summary(resnet_model)
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 224, 224)
        output = resnet_model(dummy_input)
        print(f"✓ Forward pass successful. Output shape: {output.shape}")
        
        # Test MobileNetV2
        print("\n2. Testing MobileNetV2...")
        mobilenet_model = create_model('mobilenet_v2', pretrained=True, num_classes=10)
        print_model_summary(mobilenet_model)
        
        # Test forward pass
        output = mobilenet_model(dummy_input)
        print(f"✓ Forward pass successful. Output shape: {output.shape}")
        
        print(f"\n✓ All model tests passed!")
        
    except Exception as e:
        print(f"✗ Model test failed: {e}")