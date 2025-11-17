#!/usr/bin/env python3
"""Fine-tune pruned models to recover accuracy."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ResNet18CIFAR10
from pruning.channel_pruning import ChannelPruner
from pruning.utils import count_parameters, calculate_model_size
import time


def get_data_loaders(batch_size=128):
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
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return trainloader, testloader


def evaluate(model, test_loader, device='cpu'):
    """Evaluate model accuracy."""
    model.eval()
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


def train_epoch(model, train_loader, criterion, optimizer, device='cpu'):
    """Train for one epoch."""
    model.train()
    train_loss = 0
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
    
    epoch_loss = train_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def finetune_pruned_model(model_path, method_name, pruning_ratio, num_epochs=10, 
                          learning_rate=0.001, device='cpu'):
    """Prune a model and fine-tune it."""
    
    print(f"\n{'='*70}")
    print(f"FINE-TUNING {method_name.upper()} PRUNED MODEL")
    print(f"{'='*70}")
    
    # Get data
    print("\nLoading CIFAR-10 dataset...")
    train_loader, test_loader = get_data_loaders(batch_size=128)
    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Test samples: {len(test_loader.dataset)}")
    
    # Load and prune model
    print(f"\nLoading and pruning model with {method_name.upper()}...")
    model = ResNet18CIFAR10(num_classes=10)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate before pruning
    original_acc = evaluate(model, test_loader, device)
    print(f"  Original accuracy: {original_acc:.2f}%")
    
    # Prune
    pruner = ChannelPruner(model, device=device)
    pruner.prune_by_magnitude(pruning_ratio=pruning_ratio, layer_wise=True, method=method_name)
    pruned_model = pruner.get_pruned_model()
    
    # Evaluate after pruning (before fine-tuning)
    before_finetune_acc = evaluate(pruned_model, test_loader, device)
    print(f"  After pruning (before fine-tuning): {before_finetune_acc:.2f}%")
    print(f"  Accuracy drop: {original_acc - before_finetune_acc:.2f}%")
    
    # Setup for fine-tuning
    print(f"\nFine-tuning for {num_epochs} epochs...")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Optimizer: SGD with momentum")
    
    pruned_model = pruned_model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(pruned_model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_acc = before_finetune_acc
    best_epoch = 0
    
    # Fine-tune
    for epoch in range(1, num_epochs + 1):
        print(f"\n  Epoch {epoch}/{num_epochs}")
        
        train_loss, train_acc = train_epoch(pruned_model, train_loader, criterion, optimizer, device)
        test_acc = evaluate(pruned_model, test_loader, device)
        scheduler.step()
        
        print(f"  Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.2f}%")
        print(f"  Test Acc: {test_acc:.2f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            # Save best model
            save_path = f'./models/resnet18_cifar10_{method_name}_pruned_finetuned.pth'
            torch.save({
                'model_state_dict': pruned_model.state_dict(),
                'accuracy': best_acc,
                'epoch': epoch,
                'method': method_name,
                'pruning_ratio': pruning_ratio
            }, save_path)
            print(f"  ✓ New best! Saved to {save_path}")
    
    # Final results
    print(f"\n{'='*70}")
    print(f"FINE-TUNING COMPLETE: {method_name.upper()}")
    print(f"{'='*70}")
    print(f"  Original accuracy: {original_acc:.2f}%")
    print(f"  After pruning: {before_finetune_acc:.2f}%")
    print(f"  After fine-tuning: {best_acc:.2f}% (epoch {best_epoch})")
    print(f"  Accuracy recovery: {best_acc - before_finetune_acc:+.2f}%")
    print(f"  Final vs Original: {best_acc - original_acc:+.2f}%")
    
    params = count_parameters(pruned_model)['total']
    size = calculate_model_size(pruned_model, unit='MB')
    print(f"  Parameters: {params:,}")
    print(f"  Size: {size:.2f} MB")
    
    return {
        'method': method_name,
        'original_acc': original_acc,
        'before_finetune_acc': before_finetune_acc,
        'after_finetune_acc': best_acc,
        'best_epoch': best_epoch,
        'accuracy_recovery': best_acc - before_finetune_acc,
        'final_vs_original': best_acc - original_acc
    }


def main():
    """Fine-tune all pruned models."""
    model_path = './models/resnet18_cifar10_best.pth'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pruning_ratio = 0.3
    num_epochs = 10
    learning_rate = 0.001
    
    print(f"\n{'='*70}")
    print("FINE-TUNING PRUNED MODELS")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Pruning ratio: {pruning_ratio:.1%}")
    print(f"Fine-tuning epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    
    # Methods to fine-tune (all four methods for fair comparison)
    methods = ['l1', 'l2', 'variance', 'orthogonality']
    
    all_results = {}
    for method in methods:
        results = finetune_pruned_model(
            model_path=model_path,
            method_name=method,
            pruning_ratio=pruning_ratio,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            device=device
        )
        all_results[method] = results
    
    # Summary
    print(f"\n{'='*70}")
    print("FINE-TUNING SUMMARY")
    print(f"{'='*70}\n")
    
    print(f"{'Method':<15} {'Original':<10} {'After Prune':<12} {'After FT':<12} {'Recovery':<10}")
    print("-" * 70)
    
    for method, res in all_results.items():
        print(f"{method.upper():<15} "
              f"{res['original_acc']:<10.2f}% "
              f"{res['before_finetune_acc']:<12.2f}% "
              f"{res['after_finetune_acc']:<12.2f}% "
              f"{res['accuracy_recovery']:<10.2f}%")
    
    print(f"\n{'='*70}")
    print("FINE-TUNING COMPLETE!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
