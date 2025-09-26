"""
Data loading utilities for CIFAR-10 dataset.
Author: Lawrencia
Purpose: Handle dataset loading, transforms, and data loader creation for training and testing.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os


class CIFAR10DataLoader:
    """
    CIFAR-10 data loader with proper transforms for ResNet18.
    Handles data loading, preprocessing, and augmentation.
    """
    
    def __init__(self, data_dir='./data', batch_size=128, num_workers=2):
        """
        Initialize CIFAR-10 data loader.
        
        Args:
            data_dir (str): Directory containing CIFAR-10 data
            batch_size (int): Batch size for training and testing
            num_workers (int): Number of worker processes for data loading
        """
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # CIFAR-10 classes
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                       'dog', 'frog', 'horse', 'ship', 'truck']
        self.num_classes = len(self.classes)
        
        # Define transforms
        self._setup_transforms()
        
        # Load datasets
        self._load_datasets()
        
        # Create data loaders
        self._create_data_loaders()
    
    def _setup_transforms(self):
        """Set up data transforms for training and testing."""
        # ImageNet normalization stats (commonly used for transfer learning)
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        
        # Training transforms with data augmentation
        self.train_transform = transforms.Compose([
            transforms.Resize(224),  # Resize to 224x224 for ResNet18
            transforms.RandomHorizontalFlip(p=0.5),  # Data augmentation
            transforms.RandomRotation(10),  # Additional augmentation
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
        
        # Test transforms (no augmentation)
        self.test_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
    
    def _load_datasets(self):
        """Load CIFAR-10 training and test datasets."""
        try:
            # Load training dataset
            self.train_dataset = torchvision.datasets.CIFAR10(
                root=self.data_dir,
                train=True,
                download=False,  # Assuming data is already downloaded
                transform=self.train_transform
            )
            
            # Load test dataset
            self.test_dataset = torchvision.datasets.CIFAR10(
                root=self.data_dir,
                train=False,
                download=False,
                transform=self.test_transform
            )
            
            print(f"✓ CIFAR-10 datasets loaded successfully")
            print(f"  Training samples: {len(self.train_dataset)}")
            print(f"  Test samples: {len(self.test_dataset)}")
            
        except Exception as e:
            print(f"✗ Error loading CIFAR-10 datasets: {e}")
            print("  Try setting download=True if data is not available")
            raise
    
    def _create_data_loaders(self):
        """Create PyTorch data loaders for training and testing."""
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        print(f"✓ Data loaders created")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Number of batches - Train: {len(self.train_loader)}, Test: {len(self.test_loader)}")
    
    def get_data_loaders(self):
        """
        Get training and test data loaders.
        
        Returns:
            tuple: (train_loader, test_loader)
        """
        return self.train_loader, self.test_loader
    
    def get_dataset_info(self):
        """
        Get dataset information.
        
        Returns:
            dict: Dataset information including classes, sizes, etc.
        """
        return {
            'classes': self.classes,
            'num_classes': self.num_classes,
            'train_size': len(self.train_dataset),
            'test_size': len(self.test_dataset),
            'input_shape': (3, 224, 224),  # After transforms
            'batch_size': self.batch_size
        }
    
    def visualize_sample_batch(self, num_samples=8):
        """
        Visualize a sample batch from the training set.
        
        Args:
            num_samples (int): Number of samples to visualize
        """
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Get a batch of training data
        data_iter = iter(self.train_loader)
        images, labels = next(data_iter)
        
        # Denormalize images for visualization
        def denormalize(tensor, mean, std):
            for t, m, s in zip(tensor, mean, std):
                t.mul_(s).add_(m)
            return tensor
        
        # Select samples to display
        num_samples = min(num_samples, images.size(0))
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(num_samples):
            # Denormalize and prepare image for display
            img = images[i].clone()
            img = denormalize(img, self.mean, self.std)
            img = torch.clamp(img, 0, 1)
            img = img.permute(1, 2, 0)  # CHW to HWC
            
            axes[i].imshow(img)
            axes[i].set_title(f'{self.classes[labels[i]]}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()


def create_cifar10_loaders(data_dir='./data', batch_size=128, num_workers=2):
    """
    Convenience function to create CIFAR-10 data loaders.
    
    Args:
        data_dir (str): Directory containing CIFAR-10 data
        batch_size (int): Batch size for training and testing
        num_workers (int): Number of worker processes
        
    Returns:
        tuple: (train_loader, test_loader, dataset_info)
    """
    data_loader = CIFAR10DataLoader(data_dir, batch_size, num_workers)
    train_loader, test_loader = data_loader.get_data_loaders()
    dataset_info = data_loader.get_dataset_info()
    
    return train_loader, test_loader, dataset_info


if __name__ == "__main__":
    # Test the data loader
    print("Testing CIFAR-10 Data Loader...")
    print("=" * 50)
    
    try:
        # Create data loaders
        train_loader, test_loader, info = create_cifar10_loaders(
            data_dir='./data',
            batch_size=32,
            num_workers=2
        )
        
        print(f"\nDataset Info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # Test loading a batch
        print(f"\nTesting batch loading...")
        data_iter = iter(train_loader)
        images, labels = next(data_iter)
        print(f"✓ Batch loaded successfully")
        print(f"  Images shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Labels sample: {labels[:5].tolist()}")
        
        print(f"\n✓ All tests passed!")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")