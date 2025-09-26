"""
Visualization utilities for training analysis and model evaluation.
Purpose: Create plots for training curves, model analysis, and results visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import List, Dict, Optional, Tuple
import os
import json
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
import pandas as pd


# Set style for better looking plots
plt.style.use('default')
sns.set_palette("husl")


class TrainingVisualizer:
    """
    Comprehensive visualization utilities for training analysis.
    """
    
    def __init__(self, save_dir: str = './models', figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the visualizer.
        
        Args:
            save_dir (str): Directory to save plots
            figsize (tuple): Default figure size
        """
        self.save_dir = save_dir
        self.figsize = figsize
        
        # Create save directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)
        
        # Color scheme
        self.colors = {
            'train': '#2E86AB',
            'val': '#A23B72',
            'loss': '#F18F01',
            'accuracy': '#C73E1D'
        }
    
    def plot_training_curves(self,
                           train_losses: List[float],
                           train_accuracies: List[float],
                           val_losses: List[float],
                           val_accuracies: List[float],
                           title: str = "Training Curves",
                           save_name: str = "training_curves.png") -> Figure:
        """
        Plot training and validation curves.
        
        Args:
            train_losses (list): Training losses per epoch
            train_accuracies (list): Training accuracies per epoch
            val_losses (list): Validation losses per epoch
            val_accuracies (list): Validation accuracies per epoch
            title (str): Plot title
            save_name (str): Filename to save plot
            
        Returns:
            Figure: matplotlib figure object
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        epochs = range(1, len(train_losses) + 1)
        
        # Training Loss
        axes[0, 0].plot(epochs, train_losses, label='Training Loss', 
                       color=self.colors['train'], linewidth=2)
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Validation Loss
        axes[0, 1].plot(epochs, val_losses, label='Validation Loss', 
                       color=self.colors['val'], linewidth=2)
        axes[0, 1].set_title('Validation Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Training Accuracy
        axes[1, 0].plot(epochs, train_accuracies, label='Training Accuracy', 
                       color=self.colors['train'], linewidth=2)
        axes[1, 0].set_title('Training Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy (%)')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # Validation Accuracy
        axes[1, 1].plot(epochs, val_accuracies, label='Validation Accuracy', 
                       color=self.colors['val'], linewidth=2)
        axes[1, 1].set_title('Validation Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        # Add best accuracy annotation
        best_val_acc = max(val_accuracies)
        best_epoch = val_accuracies.index(best_val_acc) + 1
        axes[1, 1].annotate(f'Best: {best_val_acc:.2f}%\n(Epoch {best_epoch})',
                           xy=(best_epoch, best_val_acc),
                           xytext=(best_epoch + len(epochs) * 0.1, best_val_acc - 5),
                           arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                           fontsize=10, ha='left')
        
        plt.tight_layout()
        
        # Save plot
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training curves saved to {save_path}")
        
        return fig
    
    def plot_loss_accuracy_combined(self,
                                   train_losses: List[float],
                                   train_accuracies: List[float],
                                   val_losses: List[float],
                                   val_accuracies: List[float],
                                   title: str = "Training Progress",
                                   save_name: str = "combined_curves.png") -> Figure:
        """
        Plot training and validation curves in a combined view.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        epochs = range(1, len(train_losses) + 1)
        
        # Loss plot
        ax1.plot(epochs, train_losses, label='Training Loss', 
                color=self.colors['train'], linewidth=2, marker='o', markersize=4)
        ax1.plot(epochs, val_losses, label='Validation Loss', 
                color=self.colors['val'], linewidth=2, marker='s', markersize=4)
        ax1.set_title('Loss Curves', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(epochs, train_accuracies, label='Training Accuracy', 
                color=self.colors['train'], linewidth=2, marker='o', markersize=4)
        ax2.plot(epochs, val_accuracies, label='Validation Accuracy', 
                color=self.colors['val'], linewidth=2, marker='s', markersize=4)
        ax2.set_title('Accuracy Curves', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Add best accuracy annotation
        best_val_acc = max(val_accuracies)
        best_epoch = val_accuracies.index(best_val_acc) + 1
        ax2.annotate(f'Best: {best_val_acc:.2f}%',
                    xy=(best_epoch, best_val_acc),
                    xytext=(best_epoch, best_val_acc + 2),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10, ha='center')
        
        plt.tight_layout()
        
        # Save plot
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Combined curves saved to {save_path}")
        
        return fig
    
    def plot_confusion_matrix(self,
                            y_true: np.ndarray,
                            y_pred: np.ndarray,
                            class_names: List[str],
                            title: str = "Confusion Matrix",
                            save_name: str = "confusion_matrix.png",
                            normalize: bool = True) -> Figure:
        """
        Plot confusion matrix.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            class_names (list): List of class names
            title (str): Plot title
            save_name (str): Filename to save plot
            normalize (bool): Whether to normalize the matrix
            
        Returns:
            Figure: matplotlib figure object
        """
        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save plot
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_per_class_accuracy(self,
                               class_accuracies: List[float],
                               class_names: List[str],
                               title: str = "Per-Class Accuracy",
                               save_name: str = "per_class_accuracy.png") -> Figure:
        """
        Plot per-class accuracy as a bar chart.
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x_pos = np.arange(len(class_names))
        bars = ax.bar(x_pos, class_accuracies, color=plt.cm.viridis(np.linspace(0, 1, len(class_names))))
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(class_names, rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, acc in zip(bars, class_accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        # Save plot
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Per-class accuracy saved to {save_path}")
        
        return fig
    
    def plot_learning_rate_schedule(self,
                                   learning_rates: List[float],
                                   title: str = "Learning Rate Schedule",
                                   save_name: str = "lr_schedule.png") -> Figure:
        """
        Plot learning rate schedule over epochs.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(learning_rates) + 1)
        ax.plot(epochs, learning_rates, marker='o', linewidth=2, markersize=4)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')  # Log scale for better visualization
        
        plt.tight_layout()
        
        # Save plot
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Learning rate schedule saved to {save_path}")
        
        return fig
    
    def create_training_report(self, metrics_data: Dict, model_name: str) -> Figure:
        """
        Create a comprehensive training report with multiple subplots.
        
        Args:
            metrics_data (dict): Dictionary containing all training metrics
            model_name (str): Name of the model
            
        Returns:
            Figure: matplotlib figure object
        """
        history = metrics_data['training_history']
        
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle(f'{model_name} - Training Report', fontsize=20, fontweight='bold')
        
        # Create grid of subplots
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        epochs = range(1, len(history['train_losses']) + 1)
        
        # 1. Combined Loss and Accuracy
        ax1 = fig.add_subplot(gs[0, :2])
        ax1_twin = ax1.twinx()
        
        # Loss curves
        line1 = ax1.plot(epochs, history['train_losses'], label='Train Loss', 
                        color='blue', linewidth=2)
        line2 = ax1.plot(epochs, history['val_losses'], label='Val Loss', 
                        color='red', linewidth=2)
        
        # Accuracy curves
        line3 = ax1_twin.plot(epochs, history['train_accuracies'], label='Train Acc', 
                             color='green', linewidth=2, linestyle='--')
        line4 = ax1_twin.plot(epochs, history['val_accuracies'], label='Val Acc', 
                             color='orange', linewidth=2, linestyle='--')
        
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color='black')
        ax1_twin.set_ylabel('Accuracy (%)', color='black')
        ax1.set_title('Training Progress Overview')
        ax1.grid(True, alpha=0.3)
        
        # Combine legends
        lines = line1 + line2 + line3 + line4
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='center right')
        
        # 2. Learning Rate Schedule
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.plot(epochs, history['learning_rates'], marker='o', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        # 3. Training Statistics
        ax3 = fig.add_subplot(gs[1, 0])
        stats_data = [
            f"Best Val Acc: {metrics_data['best_val_accuracy']:.2f}%",
            f"Final Val Acc: {metrics_data['final_val_accuracy']:.2f}%",
            f"Total Epochs: {metrics_data['total_epochs']}",
            f"Training Time: {metrics_data['total_training_time']:.1f}s",
            f"Avg Epoch Time: {metrics_data['average_epoch_time']:.1f}s"
        ]
        ax3.text(0.1, 0.5, '\\n'.join(stats_data), fontsize=12, 
                verticalalignment='center', transform=ax3.transAxes)
        ax3.set_title('Training Statistics')
        ax3.axis('off')
        
        # 4. Epoch Times
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(epochs, history['epoch_times'], marker='o', linewidth=2, color='purple')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Time (seconds)')
        ax4.set_title('Epoch Training Times')
        ax4.grid(True, alpha=0.3)
        
        # 5. Accuracy Improvement
        ax5 = fig.add_subplot(gs[1, 2])
        val_acc_diff = np.diff([0] + history['val_accuracies'])
        ax5.bar(epochs, val_acc_diff, alpha=0.7, color='green')
        ax5.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Accuracy Change (%)')
        ax5.set_title('Validation Accuracy Improvement')
        ax5.grid(True, alpha=0.3)
        
        # 6. Loss vs Accuracy Scatter
        ax6 = fig.add_subplot(gs[2, 0])
        ax6.scatter(history['val_losses'], history['val_accuracies'], 
                   c=epochs, cmap='viridis', s=50, alpha=0.7)
        ax6.set_xlabel('Validation Loss')
        ax6.set_ylabel('Validation Accuracy (%)')
        ax6.set_title('Loss vs Accuracy Relationship')
        ax6.grid(True, alpha=0.3)
        
        # 7. Training Progress Bar
        ax7 = fig.add_subplot(gs[2, 1:])
        best_epoch = metrics_data['best_epoch']
        progress_bar = np.zeros(len(epochs))
        progress_bar[:best_epoch] = 1
        
        colors = ['red' if i >= best_epoch else 'green' for i in range(len(epochs))]
        ax7.bar(epochs, [1]*len(epochs), color=colors, alpha=0.3)
        ax7.axvline(x=best_epoch, color='blue', linestyle='--', linewidth=2, 
                   label=f'Best Epoch ({best_epoch})')
        ax7.set_xlabel('Epoch')
        ax7.set_ylabel('Progress')
        ax7.set_title('Training Progress Timeline')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # Save comprehensive report
        save_path = os.path.join(self.save_dir, f'{model_name}_training_report.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training report saved to {save_path}")
        
        return fig


def load_and_visualize_metrics(metrics_file: str, 
                              model_name: str = "Model",
                              save_dir: str = "./models") -> None:
    """
    Load metrics from JSON file and create comprehensive visualizations.
    
    Args:
        metrics_file (str): Path to metrics JSON file
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
    """
    # Load metrics
    with open(metrics_file, 'r') as f:
        metrics_data = json.load(f)
    
    # Create visualizer
    visualizer = TrainingVisualizer(save_dir=save_dir)
    
    # Get training history
    history = metrics_data['training_history']
    
    # Create all visualizations
    print(f"Creating visualizations for {model_name}...")
    
    # Training curves
    visualizer.plot_training_curves(
        history['train_losses'],
        history['train_accuracies'],
        history['val_losses'],
        history['val_accuracies'],
        title=f"{model_name} - Training Curves",
        save_name=f"{model_name.lower()}_training_curves.png"
    )
    
    # Combined curves
    visualizer.plot_loss_accuracy_combined(
        history['train_losses'],
        history['train_accuracies'],
        history['val_losses'],
        history['val_accuracies'],
        title=f"{model_name} - Training Progress",
        save_name=f"{model_name.lower()}_combined_curves.png"
    )
    
    # Learning rate schedule
    visualizer.plot_learning_rate_schedule(
        history['learning_rates'],
        title=f"{model_name} - Learning Rate Schedule",
        save_name=f"{model_name.lower()}_lr_schedule.png"
    )
    
    # Comprehensive report
    visualizer.create_training_report(metrics_data, model_name)
    
    print(f"✓ All visualizations created for {model_name}")


if __name__ == "__main__":
    # Test visualization functionality
    print("Testing Visualization Module...")
    print("=" * 50)
    
    try:
        # Create dummy training data
        epochs = 10
        train_losses = [2.0 - i * 0.15 + np.random.normal(0, 0.05) for i in range(epochs)]
        train_accs = [20.0 + i * 7 + np.random.normal(0, 2) for i in range(epochs)]
        val_losses = [1.8 - i * 0.12 + np.random.normal(0, 0.08) for i in range(epochs)]
        val_accs = [25.0 + i * 6 + np.random.normal(0, 3) for i in range(epochs)]
        lrs = [0.001 * (0.9 ** i) for i in range(epochs)]
        
        # Create visualizer
        visualizer = TrainingVisualizer(save_dir='./test_plots')
        
        # Test plots
        visualizer.plot_training_curves(train_losses, train_accs, val_losses, val_accs,
                                       save_name="test_training_curves.png")
        
        visualizer.plot_loss_accuracy_combined(train_losses, train_accs, val_losses, val_accs,
                                              save_name="test_combined_curves.png")
        
        visualizer.plot_learning_rate_schedule(lrs, save_name="test_lr_schedule.png")
        
        # Test per-class accuracy
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                      'dog', 'frog', 'horse', 'ship', 'truck']
        class_accs = [75 + np.random.normal(0, 10) for _ in range(10)]
        visualizer.plot_per_class_accuracy(class_accs, class_names, save_name="test_per_class.png")
        
        print(f"✓ All visualization tests passed!")
        
    except Exception as e:
        print(f"✗ Visualization test failed: {e}")
        import traceback
        traceback.print_exc()