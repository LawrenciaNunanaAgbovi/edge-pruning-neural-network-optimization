"""
Metrics and evaluation utilities for neural network training.
Purpose: Handle accuracy calculation, loss tracking, and performance evaluation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import time
import numpy as np
from collections import defaultdict
import os
import json
from datetime import datetime


class MetricsTracker:
    """
    Track and manage training and validation metrics throughout the training process.
    """
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.learning_rates = []
        self.epoch_times = []
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.total_training_time = 0.0
    
    def update(self, 
               train_loss: float = None,
               train_acc: float = None,
               val_loss: float = None,
               val_acc: float = None,
               lr: float = None,
               epoch_time: float = None):
        """
        Update metrics for current epoch.
        
        Args:
            train_loss (float): Training loss
            train_acc (float): Training accuracy
            val_loss (float): Validation loss
            val_acc (float): Validation accuracy
            lr (float): Learning rate
            epoch_time (float): Time taken for epoch
        """
        if train_loss is not None:
            self.train_losses.append(train_loss)
        if train_acc is not None:
            self.train_accuracies.append(train_acc)
        if val_loss is not None:
            self.val_losses.append(val_loss)
        if val_acc is not None:
            self.val_accuracies.append(val_acc)
            # Update best validation accuracy
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = len(self.val_accuracies) - 1
        if lr is not None:
            self.learning_rates.append(lr)
        if epoch_time is not None:
            self.epoch_times.append(epoch_time)
            self.total_training_time += epoch_time
    
    def get_current_metrics(self) -> Dict:
        """Get current epoch metrics."""
        return {
            'epoch': len(self.train_losses),
            'train_loss': self.train_losses[-1] if self.train_losses else None,
            'train_acc': self.train_accuracies[-1] if self.train_accuracies else None,
            'val_loss': self.val_losses[-1] if self.val_losses else None,
            'val_acc': self.val_accuracies[-1] if self.val_accuracies else None,
            'lr': self.learning_rates[-1] if self.learning_rates else None,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch + 1  # 1-indexed for display
        }
    
    def get_summary(self) -> Dict:
        """Get comprehensive training summary."""
        return {
            'total_epochs': len(self.train_losses),
            'best_val_accuracy': self.best_val_acc,
            'best_epoch': self.best_epoch + 1,
            'final_train_accuracy': self.train_accuracies[-1] if self.train_accuracies else None,
            'final_val_accuracy': self.val_accuracies[-1] if self.val_accuracies else None,
            'total_training_time': self.total_training_time,
            'average_epoch_time': np.mean(self.epoch_times) if self.epoch_times else None,
            'training_history': {
                'train_losses': self.train_losses,
                'train_accuracies': self.train_accuracies,
                'val_losses': self.val_losses,
                'val_accuracies': self.val_accuracies,
                'learning_rates': self.learning_rates,
                'epoch_times': self.epoch_times
            }
        }
    
    def save_metrics(self, filepath: str):
        """Save metrics to JSON file."""
        summary = self.get_summary()
        summary['saved_at'] = datetime.now().isoformat()
        
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"✓ Metrics saved to {filepath}")
    
    def load_metrics(self, filepath: str):
        """Load metrics from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        history = data['training_history']
        self.train_losses = history['train_losses']
        self.train_accuracies = history['train_accuracies']
        self.val_losses = history['val_losses']
        self.val_accuracies = history['val_accuracies']
        self.learning_rates = history['learning_rates']
        self.epoch_times = history['epoch_times']
        self.best_val_acc = data['best_val_accuracy']
        self.best_epoch = data['best_epoch'] - 1  # Convert back to 0-indexed
        self.total_training_time = data['total_training_time']
        
        print(f"✓ Metrics loaded from {filepath}")


def calculate_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate classification accuracy.
    
    Args:
        outputs (torch.Tensor): Model predictions (logits)
        targets (torch.Tensor): Ground truth labels
        
    Returns:
        float: Accuracy as percentage
    """
    _, predicted = torch.max(outputs.data, 1)
    total = targets.size(0)
    correct = (predicted == targets).sum().item()
    return 100.0 * correct / total


def calculate_top_k_accuracy(outputs: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    """
    Calculate top-k accuracy.
    
    Args:
        outputs (torch.Tensor): Model predictions (logits)
        targets (torch.Tensor): Ground truth labels
        k (int): Number of top predictions to consider
        
    Returns:
        float: Top-k accuracy as percentage
    """
    batch_size = targets.size(0)
    _, pred = outputs.topk(k, 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
    return 100.0 * correct_k.item() / batch_size


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self, name: str, fmt: str = ':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def evaluate_model(model: nn.Module, 
                  data_loader: torch.utils.data.DataLoader,
                  criterion: nn.Module,
                  device: str,
                  num_classes: int = 10) -> Tuple[float, float, Dict]:
    """
    Comprehensive model evaluation.
    
    Args:
        model (nn.Module): Model to evaluate
        data_loader (DataLoader): Data loader for evaluation
        criterion (nn.Module): Loss function
        device (str): Device to run evaluation on
        num_classes (int): Number of classes
        
    Returns:
        tuple: (average_loss, accuracy, detailed_metrics)
    """
    model.eval()
    
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f') if num_classes >= 5 else None
    
    # For per-class accuracy
    class_correct = list(0. for i in range(num_classes))
    class_total = list(0. for i in range(num_classes))
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        start_time = time.time()
        
        for i, (images, targets) in enumerate(data_loader):
            images, targets = images.to(device), targets.to(device)
            
            # Compute output
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Measure accuracy and record loss
            acc1 = calculate_accuracy(outputs, targets)
            losses.update(loss.item(), images.size(0))
            top1.update(acc1, images.size(0))
            
            if top5 is not None:
                acc5 = calculate_top_k_accuracy(outputs, targets, k=5)
                top5.update(acc5, images.size(0))
            
            # Per-class accuracy
            _, predicted = torch.max(outputs, 1)
            c = (predicted == targets).squeeze()
            for i in range(targets.size(0)):
                label = targets[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1
            
            # Store for confusion matrix if needed
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
        
        eval_time = time.time() - start_time
    
    # Calculate per-class accuracies
    class_accuracies = []
    for i in range(num_classes):
        if class_total[i] > 0:
            class_acc = 100 * class_correct[i] / class_total[i]
            class_accuracies.append(class_acc)
        else:
            class_accuracies.append(0.0)
    
    detailed_metrics = {
        'overall_accuracy': top1.avg,
        'top5_accuracy': top5.avg if top5 is not None else None,
        'average_loss': losses.avg,
        'per_class_accuracy': class_accuracies,
        'evaluation_time': eval_time,
        'total_samples': len(data_loader.dataset),
        'predictions': all_predictions,
        'targets': all_targets
    }
    
    return losses.avg, top1.avg, detailed_metrics


def print_training_progress(epoch: int, 
                          num_epochs: int,
                          batch_idx: int,
                          num_batches: int,
                          loss: float,
                          accuracy: float,
                          lr: float,
                          batch_time: float = None):
    """
    Print formatted training progress.
    
    Args:
        epoch (int): Current epoch
        num_epochs (int): Total epochs
        batch_idx (int): Current batch index
        num_batches (int): Total batches
        loss (float): Current loss
        accuracy (float): Current accuracy
        lr (float): Current learning rate
        batch_time (float): Time per batch
    """
    progress = 100.0 * batch_idx / num_batches
    
    time_str = f", Time: {batch_time:.3f}s" if batch_time is not None else ""
    
    print(f"Epoch [{epoch:3d}/{num_epochs}] "
          f"Batch [{batch_idx:4d}/{num_batches}] ({progress:5.1f}%) "
          f"Loss: {loss:.4f}, Acc: {accuracy:6.2f}%, LR: {lr:.6f}"
          f"{time_str}")


def print_epoch_summary(epoch: int,
                       num_epochs: int,
                       train_loss: float,
                       train_acc: float,
                       val_loss: float,
                       val_acc: float,
                       lr: float,
                       epoch_time: float,
                       best_acc: float):
    """
    Print formatted epoch summary.
    
    Args:
        epoch (int): Current epoch
        num_epochs (int): Total epochs
        train_loss (float): Training loss
        train_acc (float): Training accuracy
        val_loss (float): Validation loss
        val_acc (float): Validation accuracy
        lr (float): Learning rate
        epoch_time (float): Epoch time
        best_acc (float): Best validation accuracy so far
    """
    print(f"\nEpoch [{epoch:3d}/{num_epochs}] Summary:")
    print(f"  Train: Loss {train_loss:.4f}, Acc {train_acc:6.2f}%")
    print(f"  Val:   Loss {val_loss:.4f}, Acc {val_acc:6.2f}%")
    print(f"  LR: {lr:.6f}, Time: {epoch_time:.1f}s, Best Acc: {best_acc:.2f}%")
    print("-" * 60)


if __name__ == "__main__":
    # Test metrics functionality
    print("Testing Metrics Functionality...")
    print("=" * 50)
    
    try:
        # Test MetricsTracker
        tracker = MetricsTracker()
        
        # Simulate training epochs
        for epoch in range(5):
            train_loss = 2.0 - epoch * 0.3
            train_acc = 20.0 + epoch * 15.0
            val_loss = 1.8 - epoch * 0.25
            val_acc = 25.0 + epoch * 12.0
            lr = 0.001 * (0.9 ** epoch)
            epoch_time = 120.0 + epoch * 5
            
            tracker.update(train_loss, train_acc, val_loss, val_acc, lr, epoch_time)
            
            # Print progress
            metrics = tracker.get_current_metrics()
            print(f"Epoch {metrics['epoch']}: "
                  f"Train Acc: {metrics['train_acc']:.1f}%, "
                  f"Val Acc: {metrics['val_acc']:.1f}%, "
                  f"Best: {metrics['best_val_acc']:.1f}%")
        
        # Test summary
        summary = tracker.get_summary()
        print(f"\nTraining Summary:")
        print(f"  Total Epochs: {summary['total_epochs']}")
        print(f"  Best Val Accuracy: {summary['best_val_accuracy']:.2f}%")
        print(f"  Total Training Time: {summary['total_training_time']:.1f}s")
        
        # Test accuracy calculation
        dummy_outputs = torch.randn(32, 10)  # 32 samples, 10 classes
        dummy_targets = torch.randint(0, 10, (32,))
        acc = calculate_accuracy(dummy_outputs, dummy_targets)
        print(f"  Dummy Accuracy: {acc:.2f}%")
        
        print(f"\n✓ All metrics tests passed!")
        
    except Exception as e:
        print(f"✗ Metrics test failed: {e}")