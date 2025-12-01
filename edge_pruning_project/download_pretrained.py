#!/usr/bin/env python3
"""
Download and adapt a pre-trained ResNet-18 model for CIFAR-10.
This uses a well-trained model to ensure we have a strong baseline for pruning experiments.
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import ResNet18CIFAR10
import os

def download_and_setup_model():
    """Download pre-trained ResNet-18 and adapt for CIFAR-10."""
    
    print("="*70)
    print("DOWNLOADING PRE-TRAINED RESNET-18 FOR CIFAR-10")
    print("="*70)
    
    # Initialize our model
    model = ResNet18CIFAR10(num_classes=10)
    
    # Load pre-trained weights from torchvision (trained on ImageNet)
    # We'll use this as initialization and fine-tune on CIFAR-10
    print("\nStep 1: Loading pre-trained ResNet-18 weights...")
    from torchvision.models import resnet18, ResNet18_Weights
    
    pretrained_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    
    # Copy compatible layers
    print("Step 2: Adapting weights for CIFAR-10 architecture...")
    
    # Our model and pretrained model have similar structure
    # Copy layer weights where dimensions match
    model_dict = model.state_dict()
    pretrained_dict = pretrained_model.state_dict()
    
    # Filter out layers that don't match (like fc layer due to different num_classes)
    pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                      if k in model_dict and v.shape == model_dict[k].shape}
    
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    
    print(f"  Loaded {len(pretrained_dict)} layers from pre-trained model")
    
    # Fine-tune on CIFAR-10 for a few epochs to adapt
    print("\nStep 3: Fine-tuning on CIFAR-10 (this will take ~30-45 minutes)...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Using device: {device}")
    
    model = model.to(device)
    
    # Load CIFAR-10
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
    
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    
    # Fine-tune for 20 epochs
    num_epochs = 20
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(trainloader):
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
                print(f'  Epoch [{epoch+1}/{num_epochs}] Batch [{batch_idx+1}/{len(trainloader)}] '
                      f'Loss: {train_loss/(batch_idx+1):.3f} | Acc: {100.*correct/total:.2f}%')
        
        # Evaluation
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()
        
        test_acc = 100. * test_correct / test_total
        train_acc = 100. * correct / total
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%')
        
        if test_acc > best_acc:
            best_acc = test_acc
            # Save best model
            os.makedirs('./models', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'accuracy': test_acc,
                'model_info': {
                    'architecture': 'ResNet18',
                    'dataset': 'CIFAR-10',
                    'num_classes': 10,
                    'source': 'Pre-trained on ImageNet, fine-tuned on CIFAR-10'
                }
            }, './models/resnet18_cifar10_best.pth')
            print(f'  ✓ New best model saved! Accuracy: {best_acc:.2f}%')
        
        scheduler.step()
        print()
    
    print("\n" + "="*70)
    print("FINE-TUNING COMPLETE!")
    print("="*70)
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    print(f"Model saved to: ./models/resnet18_cifar10_best.pth")
    print("\nYou can now run comprehensive_evaluation.py")
    print("="*70)
    
    return best_acc


if __name__ == "__main__":
    accuracy = download_and_setup_model()
