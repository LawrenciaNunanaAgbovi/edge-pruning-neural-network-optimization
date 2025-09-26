"""
Training module for neural network models.
Purpose: Handle model training, validation, and checkpoint management.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
from typing import Dict, Optional, Tuple, Callable
from datetime import datetime

from model import create_model, save_model, print_model_summary
from dataloader import create_cifar10_loaders
from metrics import MetricsTracker, evaluate_model, calculate_accuracy, print_training_progress, print_epoch_summary


class ModelTrainer:
    """
    Comprehensive model trainer with support for different architectures,
    optimizers, and training strategies.
    """
    
    def __init__(self,
                 model_name: str = 'resnet18',
                 data_dir: str = './data',
                 model_dir: str = './models',
                 device: str = None,
                 num_classes: int = 10,
                 pretrained: bool = True):
        """
        Initialize the model trainer.
        
        Args:
            model_name (str): Name of the model architecture
            data_dir (str): Directory containing training data
            model_dir (str): Directory to save model checkpoints
            device (str): Device to train on ('cuda', 'cpu', or None for auto)
            num_classes (int): Number of output classes
            pretrained (bool): Whether to use pretrained weights
        """
        self.model_name = model_name
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.num_classes = num_classes
        self.pretrained = pretrained
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🚀 ModelTrainer initialized")
        print(f"   Model: {model_name}")
        print(f"   Device: {self.device}")
        print(f"   Data directory: {data_dir}")
        print(f"   Model directory: {model_dir}")
        
        # Create model directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)
        
        # Initialize components
        self.model = None
        self.train_loader = None
        self.test_loader = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.metrics_tracker = MetricsTracker()
    
    def setup_model(self):
        """Setup and initialize the model."""
        print(f"\n📋 Setting up {self.model_name} model...")
        
        # Create model
        self.model = create_model(
            model_name=self.model_name,
            pretrained=self.pretrained,
            num_classes=self.num_classes
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Print model summary
        print_model_summary(self.model, str(self.device))
        
        print(f"✓ Model setup complete")
    
    def setup_data(self, batch_size: int = 128, num_workers: int = 2):
        """Setup data loaders."""
        print(f"\n📊 Setting up data loaders...")
        
        self.train_loader, self.test_loader, self.dataset_info = create_cifar10_loaders(
            data_dir=self.data_dir,
            batch_size=batch_size,
            num_workers=num_workers
        )
        
        print(f"✓ Data loaders setup complete")
        print(f"   Batch size: {batch_size}")
        print(f"   Training batches: {len(self.train_loader)}")
        print(f"   Test batches: {len(self.test_loader)}")
    
    def setup_training(self,
                      optimizer_name: str = 'adam',
                      learning_rate: float = 0.001,
                      weight_decay: float = 1e-4,
                      scheduler_name: str = 'step',
                      scheduler_params: Dict = None):
        """
        Setup optimizer, scheduler, and loss function.
        
        Args:
            optimizer_name (str): Name of optimizer ('adam', 'sgd', 'adamw')
            learning_rate (float): Initial learning rate
            weight_decay (float): Weight decay for regularization
            scheduler_name (str): Name of scheduler ('step', 'cosine', 'plateau')
            scheduler_params (dict): Parameters for the scheduler
        """
        print(f"\n⚙️  Setting up training components...")
        
        # Setup loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer
        if optimizer_name.lower() == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name.lower() == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=weight_decay
            )
        elif optimizer_name.lower() == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        
        # Setup scheduler
        if scheduler_params is None:
            scheduler_params = {}
        
        if scheduler_name.lower() == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_params.get('step_size', 7),
                gamma=scheduler_params.get('gamma', 0.1)
            )
        elif scheduler_name.lower() == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_params.get('T_max', 50)
            )
        elif scheduler_name.lower() == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                patience=scheduler_params.get('patience', 5),
                factor=scheduler_params.get('factor', 0.5)
            )
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_name}")
        
        print(f"✓ Training setup complete")
        print(f"   Optimizer: {optimizer_name.upper()}")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Weight decay: {weight_decay}")
        print(f"   Scheduler: {scheduler_name}")
    
    def train_epoch(self, epoch: int, print_frequency: int = 100) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            epoch (int): Current epoch number
            print_frequency (int): Print progress every N batches
            
        Returns:
            tuple: (average_loss, average_accuracy)
        """
        self.model.train()
        
        running_loss = 0.0
        running_correct = 0
        total_samples = 0
        
        start_time = time.time()
        
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += targets.size(0)
            running_correct += (predicted == targets).sum().item()
            
            # Print progress
            if batch_idx % print_frequency == 0:
                batch_time = (time.time() - start_time) / (batch_idx + 1)
                current_acc = 100.0 * running_correct / total_samples
                current_lr = self.optimizer.param_groups[0]['lr']
                
                print_training_progress(
                    epoch, self.num_epochs, batch_idx, len(self.train_loader),
                    loss.item(), current_acc, current_lr, batch_time
                )
        
        # Calculate epoch averages
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100.0 * running_correct / total_samples
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self) -> Tuple[float, float]:
        """
        Validate the model on test set.
        
        Returns:
            tuple: (average_loss, accuracy)
        """
        val_loss, val_acc, _ = evaluate_model(
            self.model, self.test_loader, self.criterion, str(self.device), self.num_classes
        )
        return val_loss, val_acc
    
    def train(self,
              num_epochs: int = 15,
              save_best: bool = True,
              save_frequency: int = 5,
              early_stopping_patience: int = None) -> Dict:
        """
        Complete training loop.
        
        Args:
            num_epochs (int): Number of epochs to train
            save_best (bool): Whether to save best model
            save_frequency (int): Save model every N epochs
            early_stopping_patience (int): Stop if no improvement for N epochs
            
        Returns:
            dict: Training results and metrics
        """
        self.num_epochs = num_epochs
        
        print(f"\n🎯 Starting training for {num_epochs} epochs...")
        print("=" * 80)
        
        # Reset metrics tracker
        self.metrics_tracker.reset()
        
        # Early stopping variables
        best_val_acc = 0.0
        epochs_without_improvement = 0
        
        # Training loop
        total_start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            
            # Update learning rate scheduler
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_acc)
            else:
                self.scheduler.step()
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update metrics
            self.metrics_tracker.update(
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
                lr=current_lr,
                epoch_time=epoch_time
            )
            
            # Print epoch summary
            print_epoch_summary(
                epoch, num_epochs, train_loss, train_acc,
                val_loss, val_acc, current_lr, epoch_time,
                self.metrics_tracker.best_val_acc
            )
            
            # Save best model
            if save_best and val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_without_improvement = 0
                
                best_model_path = os.path.join(self.model_dir, f'{self.model_name}_cifar10_best.pth')
                save_model(
                    self.model, best_model_path, self.optimizer,
                    epoch, val_loss, val_acc,
                    additional_info={
                        'model_name': self.model_name,
                        'dataset': 'CIFAR-10',
                        'num_classes': self.num_classes,
                        'training_time': time.time() - total_start_time
                    }
                )
                print(f"🎉 New best model saved! Validation accuracy: {val_acc:.2f}%")
            else:
                epochs_without_improvement += 1
            
            # Save periodic checkpoint
            if epoch % save_frequency == 0:
                checkpoint_path = os.path.join(self.model_dir, f'{self.model_name}_cifar10_epoch_{epoch}.pth')
                save_model(
                    self.model, checkpoint_path, self.optimizer,
                    epoch, val_loss, val_acc
                )
            
            # Early stopping
            if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
                print(f"🛑 Early stopping triggered after {epochs_without_improvement} epochs without improvement")
                break
        
        # Training completed
        total_training_time = time.time() - total_start_time
        
        # Save final model
        final_model_path = os.path.join(self.model_dir, f'{self.model_name}_cifar10_final.pth')
        save_model(
            self.model, final_model_path, self.optimizer,
            epoch, val_loss, val_acc,
            additional_info={
                'model_name': self.model_name,
                'dataset': 'CIFAR-10',
                'num_classes': self.num_classes,
                'total_training_time': total_training_time,
                'final_epoch': epoch
            }
        )
        
        # Save metrics
        metrics_path = os.path.join(self.model_dir, f'{self.model_name}_cifar10_metrics.json')
        self.metrics_tracker.save_metrics(metrics_path)
        
        # Print final results
        print("\n" + "=" * 80)
        print("🏁 TRAINING COMPLETED!")
        print("=" * 80)
        
        summary = self.metrics_tracker.get_summary()
        print(f"📊 Final Results:")
        print(f"   Best Validation Accuracy: {summary['best_val_accuracy']:.2f}% (Epoch {summary['best_epoch']})")
        print(f"   Final Validation Accuracy: {summary['final_val_accuracy']:.2f}%")
        print(f"   Total Training Time: {total_training_time:.1f}s")
        print(f"   Average Time per Epoch: {total_training_time/epoch:.1f}s")
        
        return summary


def train_baseline_model(model_name: str = 'resnet18',
                        data_dir: str = './data',
                        model_dir: str = './models',
                        num_epochs: int = 15,
                        batch_size: int = 128,
                        learning_rate: float = 0.001,
                        device: str = None) -> Dict:
    """
    Convenience function to train a baseline model with default settings.
    
    Args:
        model_name (str): Model architecture name
        data_dir (str): Data directory
        model_dir (str): Model save directory
        num_epochs (int): Number of training epochs
        batch_size (int): Batch size
        learning_rate (float): Learning rate
        device (str): Training device
        
    Returns:
        dict: Training results
    """
    # Create trainer
    trainer = ModelTrainer(
        model_name=model_name,
        data_dir=data_dir,
        model_dir=model_dir,
        device=device
    )
    
    # Setup components
    trainer.setup_model()
    trainer.setup_data(batch_size=batch_size)
    trainer.setup_training(learning_rate=learning_rate)
    
    # Train model
    results = trainer.train(num_epochs=num_epochs)
    
    return results


if __name__ == "__main__":
    # Test training functionality
    print("Testing Training Module...")
    print("=" * 50)
    
    try:
        # Test with a small example (2 epochs for quick testing)
        results = train_baseline_model(
            model_name='resnet18',
            data_dir='./data',
            model_dir='./models',
            num_epochs=2,
            batch_size=64,
            learning_rate=0.001
        )
        
        print(f"\n✓ Training test completed successfully!")
        print(f"  Best accuracy: {results['best_val_accuracy']:.2f}%")
        
    except Exception as e:
        print(f"✗ Training test failed: {e}")
        import traceback
        traceback.print_exc()