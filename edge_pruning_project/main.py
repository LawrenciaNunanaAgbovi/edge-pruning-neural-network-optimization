"""
Main entry point for the Structured Neural Network Pruning project.
Purpose: Orchestrate training, evaluation, and analysis of baseline models for CIFAR-10.
"""

import argparse
import os
import sys
import time
from datetime import datetime

# Import project modules
from train import train_baseline_model, ModelTrainer
from model import create_model, print_model_summary
from dataloader import create_cifar10_loaders
from metrics import MetricsTracker
from visualize import load_and_visualize_metrics, TrainingVisualizer


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Structured Neural Network Pruning for Edge Deployment'
    )
    
    # Model arguments
    parser.add_argument('--model', type=str, default='resnet18',
                       choices=['resnet18', 'mobilenet_v2'],
                       help='Model architecture to use (resnet18 is custom implementation)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=15,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd', 'adamw'],
                       help='Optimizer to use')
    parser.add_argument('--scheduler', type=str, default='step',
                       choices=['step', 'cosine', 'plateau'],
                       help='Learning rate scheduler')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Directory containing CIFAR-10 data')
    parser.add_argument('--num-workers', type=int, default=2,
                       help='Number of data loader workers')
    
    # Output arguments
    parser.add_argument('--model-dir', type=str, default='./models',
                       help='Directory to save trained models')
    parser.add_argument('--save-frequency', type=int, default=5,
                       help='Save model every N epochs')
    
    # Execution arguments
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'evaluate', 'visualize', 'all'],
                       help='Execution mode')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cpu', 'cuda'],
                       help='Device to use (auto-detected if not specified)')
    
    # Additional options
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    parser.add_argument('--early-stopping', type=int, default=None,
                       help='Early stopping patience (epochs)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()


def setup_environment(args):
    """Setup environment and directories."""
    # Set random seeds
    import torch
    import numpy as np
    import random
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Create directories
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    
    print(f"🔧 Environment Setup Complete")
    print(f"   Random seed: {args.seed}")
    print(f"   Model directory: {args.model_dir}")
    print(f"   Data directory: {args.data_dir}")


def print_configuration(args):
    """Print training configuration."""
    print("\n" + "=" * 80)
    print("🎯 STRUCTURED NEURAL NETWORK PRUNING - BASELINE TRAINING")
    print("=" * 80)
    print(f"📋 Configuration:")
    print(f"   Model: {args.model}")
    print(f"   Mode: {args.mode}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Learning Rate: {args.learning_rate}")
    print(f"   Optimizer: {args.optimizer}")
    print(f"   Scheduler: {args.scheduler}")
    print(f"   Pretrained: {args.pretrained}")
    print(f"   Device: {args.device if args.device else 'auto-detect'}")
    print(f"   Early Stopping: {args.early_stopping if args.early_stopping else 'disabled'}")
    print("=" * 80)


def train_model(args):
    """Train the baseline model."""
    print(f"\n🚀 Starting baseline training for {args.model}...")
    
    start_time = time.time()
    
    # Create trainer
    trainer = ModelTrainer(
        model_name=args.model,
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        device=args.device,
        pretrained=args.pretrained
    )
    
    # Setup components
    trainer.setup_model()
    trainer.setup_data(batch_size=args.batch_size, num_workers=args.num_workers)
    
    # Setup training with custom parameters
    scheduler_params = {}
    if args.scheduler == 'step':
        scheduler_params = {'step_size': max(1, args.epochs // 3), 'gamma': 0.1}
    elif args.scheduler == 'cosine':
        scheduler_params = {'T_max': args.epochs}
    
    trainer.setup_training(
        optimizer_name=args.optimizer,
        learning_rate=args.learning_rate,
        scheduler_name=args.scheduler,
        scheduler_params=scheduler_params
    )
    
    # Train model
    results = trainer.train(
        num_epochs=args.epochs,
        save_frequency=args.save_frequency,
        early_stopping_patience=args.early_stopping
    )
    
    total_time = time.time() - start_time
    
    print(f"\n🎉 Training completed in {total_time:.1f} seconds!")
    print(f"📊 Results Summary:")
    print(f"   Best Validation Accuracy: {results['best_val_accuracy']:.2f}%")
    print(f"   Final Validation Accuracy: {results['final_val_accuracy']:.2f}%")
    print(f"   Total Training Time: {results['total_training_time']:.1f}s")
    
    return results


def evaluate_model(args):
    """Evaluate a trained model."""
    print(f"\n📊 Evaluating {args.model} model...")
    
    # Look for best model checkpoint
    best_model_path = os.path.join(args.model_dir, f'{args.model}_cifar10_best.pth')
    
    if not os.path.exists(best_model_path):
        print(f"❌ Best model not found at {best_model_path}")
        print("   Please train the model first using --mode train")
        return None
    
    # Load model and evaluate
    import torch
    from model import load_model, ResNet18CIFAR10, MobileNetV2CIFAR10
    
    # Select model class
    if args.model == 'resnet18':
        model_class = ResNet18CIFAR10
    elif args.model == 'mobilenet_v2':
        model_class = MobileNetV2CIFAR10
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(
        model_class, best_model_path, str(device),
        pretrained=args.pretrained, num_classes=10
    )
    
    # Load data
    _, test_loader, dataset_info = create_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Evaluate
    from metrics import evaluate_model
    import torch.nn as nn
    
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, detailed_metrics = evaluate_model(
        model, test_loader, criterion, str(device), 10
    )
    
    print(f"📈 Evaluation Results:")
    print(f"   Test Loss: {test_loss:.4f}")
    print(f"   Test Accuracy: {test_acc:.2f}%")
    print(f"   Evaluation Time: {detailed_metrics['evaluation_time']:.2f}s")
    print(f"   Total Test Samples: {detailed_metrics['total_samples']}")
    
    # Print per-class accuracies
    class_names = dataset_info['classes']
    print(f"\n📋 Per-Class Accuracies:")
    for i, (class_name, acc) in enumerate(zip(class_names, detailed_metrics['per_class_accuracy'])):
        print(f"   {class_name:12}: {acc:6.2f}%")
    
    return detailed_metrics


def visualize_results(args):
    """Create visualizations for training results."""
    print(f"\n📊 Creating visualizations for {args.model}...")
    
    # Look for metrics file
    metrics_file = os.path.join(args.model_dir, f'{args.model}_cifar10_metrics.json')
    
    if not os.path.exists(metrics_file):
        print(f"❌ Metrics file not found at {metrics_file}")
        print("   Please train the model first using --mode train")
        return
    
    # Create visualizations
    load_and_visualize_metrics(
        metrics_file=metrics_file,
        model_name=args.model.upper(),
        save_dir=args.model_dir
    )
    
    print(f"✅ Visualizations created and saved to {args.model_dir}")


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_arguments()
    
    # Print configuration
    print_configuration(args)
    
    # Setup environment
    setup_environment(args)
    
    try:
        # Execute based on mode
        if args.mode == 'train':
            results = train_model(args)
        elif args.mode == 'evaluate':
            results = evaluate_model(args)
        elif args.mode == 'visualize':
            visualize_results(args)
        elif args.mode == 'all':
            # Execute all modes in sequence
            print(f"\n🔄 Executing complete pipeline...")
            
            # Train
            results = train_model(args)
            
            # Evaluate
            print(f"\n" + "-" * 80)
            eval_results = evaluate_model(args)
            
            # Visualize
            print(f"\n" + "-" * 80)
            visualize_results(args)
            
            print(f"\n🎊 Complete pipeline finished successfully!")
        
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
    
    except KeyboardInterrupt:
        print(f"\n⏹️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print(f"\n✅ Execution completed successfully!")


if __name__ == "__main__":
    main()
