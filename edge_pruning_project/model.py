"""
Model architecture definitions for neural network pruning project.
Purpose: Define ResNet18 and other CNN architectures with modifications for CIFAR-10.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Any, Optional


class ResNet18CIFAR10(nn.Module):
    """
    ResNet18 model adapted for CIFAR-10 classification.
    Uses pretrained ImageNet weights and modifies the final layer for 10 classes.
    """
    
    def __init__(self, pretrained: bool = True, num_classes: int = 10):
        """
        Initialize ResNet18 for CIFAR-10.
        
        Args:
            pretrained (bool): Whether to use pretrained ImageNet weights
            num_classes (int): Number of output classes (10 for CIFAR-10)
        """
        super(ResNet18CIFAR10, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        
        # Load pretrained ResNet18
        self.resnet = models.resnet18(pretrained=pretrained)
        
        # Get the number of features in the final layer
        self.num_features = self.resnet.fc.in_features
        
        # Replace the final fully connected layer for CIFAR-10 (10 classes)
        self.resnet.fc = nn.Linear(self.num_features, num_classes)
        
        # Initialize the new final layer
        if pretrained:
            nn.init.xavier_uniform_(self.resnet.fc.weight)
            nn.init.constant_(self.resnet.fc.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        return self.resnet(x)
    
    def get_feature_extractor(self) -> nn.Module:
        """
        Get the feature extractor (all layers except the final classifier).
        
        Returns:
            nn.Module: Feature extractor module
        """
        return nn.Sequential(*list(self.resnet.children())[:-1])
    
    def get_classifier(self) -> nn.Module:
        """
        Get the classifier layer.
        
        Returns:
            nn.Module: Classifier module
        """
        return self.resnet.fc
    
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
            'model_name': 'ResNet18-CIFAR10',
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
    MobileNetV2 model adapted for CIFAR-10 classification.
    Lightweight alternative to ResNet18 for edge deployment.
    """
    
    def __init__(self, pretrained: bool = True, num_classes: int = 10):
        """
        Initialize MobileNetV2 for CIFAR-10.
        
        Args:
            pretrained (bool): Whether to use pretrained ImageNet weights
            num_classes (int): Number of output classes (10 for CIFAR-10)
        """
        super(MobileNetV2CIFAR10, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        
        # Load pretrained MobileNetV2
        self.mobilenet = models.mobilenet_v2(pretrained=pretrained)
        
        # Get the number of features in the final layer
        self.num_features = self.mobilenet.classifier[1].in_features
        
        # Replace the final classifier for CIFAR-10
        self.mobilenet.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.num_features, num_classes)
        )
        
        # Initialize the new final layer
        if pretrained:
            nn.init.xavier_uniform_(self.mobilenet.classifier[1].weight)
            nn.init.constant_(self.mobilenet.classifier[1].bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.mobilenet(x)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': 'MobileNetV2-CIFAR10',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2),
            'num_classes': self.num_classes,
            'pretrained': self.pretrained,
            'input_shape': (3, 224, 224)
        }


def create_model(model_name: str = 'resnet18', 
                pretrained: bool = True, 
                num_classes: int = 10) -> nn.Module:
    """
    Factory function to create different model architectures.
    
    Args:
        model_name (str): Name of the model ('resnet18', 'mobilenet_v2')
        pretrained (bool): Whether to use pretrained weights
        num_classes (int): Number of output classes
        
    Returns:
        nn.Module: The created model
        
    Raises:
        ValueError: If model_name is not supported
    """
    model_name = model_name.lower()
    
    if model_name == 'resnet18':
        return ResNet18CIFAR10(pretrained=pretrained, num_classes=num_classes)
    elif model_name == 'mobilenet_v2':
        return MobileNetV2CIFAR10(pretrained=pretrained, num_classes=num_classes)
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