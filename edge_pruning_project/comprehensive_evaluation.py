#!/usr/bin/env python3
"""
Comprehensive Evaluation Pipeline for Research Paper
Runs complete evaluation: pruning -> evaluation -> fine-tuning -> results
Saves all data for reproducibility and paper generation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner
from pruning.utils import count_parameters, calculate_model_size
import json
import time
from datetime import datetime
from pathlib import Path


def get_data_loaders(batch_size=128, train_subset_ratio=0.3):
    """Get CIFAR-10 train and test loaders."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    
    # Use subset of training data for faster fine-tuning
    if train_subset_ratio < 1.0:
        subset_size = int(len(trainset) * train_subset_ratio)
        indices = torch.randperm(len(trainset))[:subset_size]
        trainset = torch.utils.data.Subset(trainset, indices)
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader


def evaluate_model(model, test_loader, device='cpu'):
    """Evaluate model accuracy on test set."""
    model.eval()
    model.to(device)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    accuracy = 100. * correct / total
    return accuracy


def fine_tune_model(model, train_loader, test_loader, num_epochs=10, learning_rate=0.001, device='cpu'):
    """Fine-tune pruned model and track progress."""
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    training_history = {
        'train_losses': [],
        'train_accuracies': [],
        'test_accuracies': [],
        'learning_rates': []
    }
    
    best_acc = 0.0
    best_epoch = 0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f'    Batch [{batch_idx + 1}/{len(train_loader)}] '
                      f'Loss: {train_loss/(batch_idx+1):.3f} | Acc: {100.*correct/total:.2f}%')
        
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # Evaluation
        test_acc = evaluate_model(model, test_loader, device)
        
        # Record history
        training_history['train_losses'].append(train_loss)
        training_history['train_accuracies'].append(train_acc)
        training_history['test_accuracies'].append(test_acc)
        training_history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        print(f'  Epoch {epoch + 1}/{num_epochs}')
        print(f'  Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.2f}%')
        print(f'  Test Acc: {test_acc:.2f}%')
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            print(f'  ✓ New best accuracy!')
        
        scheduler.step()
        print()
    
    return training_history, best_acc, best_epoch


def evaluate_pruning_method(method_name, model_path, pruning_ratio, train_loader, test_loader, 
                            num_epochs=10, device='cpu'):
    """
    Complete evaluation pipeline for one pruning method.
    Returns all metrics and training history.
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING {method_name.upper()} PRUNING METHOD")
    print(f"{'='*70}\n")
    
    # Step 1: Load original model and evaluate
    print("Step 1: Loading original model...")
    model = ResNet18CIFAR10(num_classes=10)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    original_params = count_parameters(model)['total']
    original_size = calculate_model_size(model, unit='MB')
    
    print(f"  Evaluating original model...")
    original_accuracy = evaluate_model(model, test_loader, device)
    print(f"  Original accuracy: {original_accuracy:.2f}%")
    print(f"  Parameters: {original_params:,}")
    print(f"  Size: {original_size:.2f} MB")
    
    # Step 2: Apply pruning
    print(f"\nStep 2: Applying {method_name} pruning (ratio: {pruning_ratio:.1%})...")
    pruner = ChannelPruner(model, device=device)
    
    pruner.prune_by_magnitude(
        pruning_ratio=pruning_ratio,
        layer_wise=True,
        method=method_name
    )
    
    pruned_model = pruner.get_pruned_model()
    pruned_params = count_parameters(pruned_model)['total']
    pruned_size = calculate_model_size(pruned_model, unit='MB')
    compression_ratio = original_params / pruned_params
    
    print(f"  Pruned model stats:")
    print(f"    Parameters: {original_params:,} → {pruned_params:,}")
    print(f"    Compression: {compression_ratio:.2f}×")
    print(f"    Size: {original_size:.2f} MB → {pruned_size:.2f} MB")
    
    # Step 3: Evaluate pruned model (before fine-tuning)
    print(f"\nStep 3: Evaluating pruned model (before fine-tuning)...")
    after_pruning_accuracy = evaluate_model(pruned_model, test_loader, device)
    accuracy_drop = original_accuracy - after_pruning_accuracy
    
    print(f"  After pruning accuracy: {after_pruning_accuracy:.2f}%")
    print(f"  Accuracy drop: {accuracy_drop:.2f}%")
    
    # Step 4: Fine-tune
    print(f"\nStep 4: Fine-tuning for {num_epochs} epochs...")
    training_history, best_acc, best_epoch = fine_tune_model(
        pruned_model, train_loader, test_loader, 
        num_epochs=num_epochs, 
        learning_rate=0.001,
        device=device
    )
    
    final_accuracy = training_history['test_accuracies'][-1]
    accuracy_recovery = best_acc - after_pruning_accuracy
    final_vs_original = best_acc - original_accuracy
    
    print(f"\nFinal Results for {method_name.upper()}:")
    print(f"  Original accuracy: {original_accuracy:.2f}%")
    print(f"  After pruning: {after_pruning_accuracy:.2f}%")
    print(f"  Best after fine-tuning: {best_acc:.2f}% (epoch {best_epoch})")
    print(f"  Final accuracy: {final_accuracy:.2f}%")
    print(f"  Accuracy recovery: +{accuracy_recovery:.2f}%")
    print(f"  Final vs Original: {final_vs_original:+.2f}%")
    
    # Compile results
    results = {
        'method': method_name,
        'original_accuracy': original_accuracy,
        'original_params': original_params,
        'original_size_mb': original_size,
        'after_pruning_accuracy': after_pruning_accuracy,
        'pruned_params': pruned_params,
        'pruned_size_mb': pruned_size,
        'compression_ratio': compression_ratio,
        'accuracy_drop': accuracy_drop,
        'best_accuracy': best_acc,
        'best_epoch': best_epoch,
        'final_accuracy': final_accuracy,
        'accuracy_recovery': accuracy_recovery,
        'final_vs_original': final_vs_original,
        'training_history': training_history
    }
    
    # Save pruned and fine-tuned model
    save_path = f'./models/resnet18_cifar10_{method_name}_pruned_finetuned.pth'
    torch.save({
        'model_state_dict': pruned_model.state_dict(),
        'results': results,
        'timestamp': datetime.now().isoformat()
    }, save_path)
    print(f"\n✓ Saved fine-tuned model to {save_path}")
    
    return results


def main():
    """Run comprehensive evaluation for all pruning methods."""
    print("\n" + "="*70)
    print("COMPREHENSIVE EVALUATION PIPELINE")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Configuration
    model_path = './models/resnet18_cifar10_best.pth'
    pruning_ratio = 0.3
    num_epochs = 90  # Standard epoch count for full workflow
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\nConfiguration:")
    print(f"  Device: {device}")
    print(f"  Pruning ratio: {pruning_ratio:.1%}")
    print(f"  Fine-tuning epochs: {num_epochs}")
    print(f"  Model: {model_path}")
    
    # Load data
    print("\nLoading CIFAR-10 dataset...")
    train_loader, test_loader = get_data_loaders(batch_size=128, train_subset_ratio=0.3)
    print(f"  Train samples: {len(train_loader.dataset)} (30% subset for speed)")
    print(f"  Test samples: {len(test_loader.dataset)}")
    
    # Evaluate all methods
    methods = ['l1', 'l2', 'variance', 'orthogonality']
    all_results = {}
    
    start_time = time.time()
    
    for method in methods:
        method_start = time.time()
        
        results = evaluate_pruning_method(
            method_name=method,
            model_path=model_path,
            pruning_ratio=pruning_ratio,
            train_loader=train_loader,
            test_loader=test_loader,
            num_epochs=num_epochs,
            device=device
        )
        
        all_results[method] = results
        
        method_time = time.time() - method_start
        print(f"\n{'='*70}")
        print(f"{method.upper()} evaluation completed in {method_time/60:.1f} minutes")
        print(f"{'='*70}\n")
    
    total_time = time.time() - start_time
    
    # Save all results to JSON
    results_file = './evaluation_results.json'
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'configuration': {
                'pruning_ratio': pruning_ratio,
                'num_epochs': num_epochs,
                'device': device,
                'model_path': model_path
            },
            'results': all_results,
            'total_time_seconds': total_time
        }, f, indent=2)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print(f"\nTotal time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {results_file}")
    
    # Print summary table
    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)
    print(f"\n{'Method':<15} {'Original':<10} {'After Prune':<12} {'Best FT':<12} {'Recovery':<10}")
    print("-" * 70)
    
    for method in methods:
        r = all_results[method]
        print(f"{method.upper():<15} {r['original_accuracy']:<10.2f}% "
              f"{r['after_pruning_accuracy']:<12.2f}% {r['best_accuracy']:<12.2f}% "
              f"+{r['accuracy_recovery']:<9.2f}%")
    
    print("\n" + "="*70)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    return all_results


if __name__ == "__main__":
    main()
