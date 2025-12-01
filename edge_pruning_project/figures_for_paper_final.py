#!/usr/bin/env python3
"""
Generate final tables and figures using actual evaluation results.
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# Load actual results
with open('evaluation_results.json', 'r') as f:
    data = json.load(f)

results = data['results']
output_dir = Path('./paper_figures')
output_dir.mkdir(exist_ok=True)

print("Generating final tables and figures with actual results...")
print("=" * 70)

# Extract data
methods = ['l1', 'l2', 'variance', 'orthogonality']
method_labels = ['L1', 'L2', 'Variance', 'Orthogonality']

# Actual results from evaluation
original_params = 11_181_642
pruned_params = 5_511_842
compression_ratio = 2.03

# ============================================================================
# TABLE 3: Accuracy Comparison (UPDATED WITH REAL DATA)
# ============================================================================

print("\n[TABLE 3] Accuracy Comparison with Actual Results")
print("-" * 70)

accuracy_data = {
    'Method': method_labels,
    'Original (%)': [results[m]['original_accuracy'] for m in methods],
    'After Pruning (%)': [results[m]['after_pruning_accuracy'] for m in methods],
    'After Fine-tuning (%)': [results[m]['best_accuracy'] for m in methods],
    'Accuracy Drop (%)': [results[m]['accuracy_drop'] for m in methods],
    'Recovery (%)': [results[m]['accuracy_recovery'] for m in methods],
    'Final vs Original (%)': [results[m]['final_vs_original'] for m in methods]
}

df_accuracy = pd.DataFrame(accuracy_data)
print(df_accuracy.to_string(index=False))
df_accuracy.to_csv(output_dir / 'table3_accuracy_comparison_final.csv', index=False)
print(f"\n✓ Saved to {output_dir / 'table3_accuracy_comparison_final.csv'}")

# ============================================================================
# FIGURE 1: Accuracy Comparison Bar Chart (ACTUAL DATA)
# ============================================================================

print("\n[FIGURE 1] Generating accuracy comparison (actual results)...")

fig, ax = plt.subplots(figsize=(12, 7))

x = np.arange(len(method_labels))
width = 0.25

original = [results[m]['original_accuracy'] for m in methods]
after_pruning = [results[m]['after_pruning_accuracy'] for m in methods]
after_finetuning = [results[m]['best_accuracy'] for m in methods]

bars1 = ax.bar(x - width, original, width, label='Original', color='#3498db', alpha=0.8)
bars2 = ax.bar(x, after_pruning, width, label='After Pruning', color='#e74c3c', alpha=0.8)
bars3 = ax.bar(x + width, after_finetuning, width, label='After Fine-tuning', color='#2ecc71', alpha=0.8)

ax.set_xlabel('Pruning Method', fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontweight='bold')
ax.set_title('Accuracy Comparison Across Pruning Methods', fontweight='bold', fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(method_labels)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(output_dir / 'figure1_accuracy_comparison_final.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure1_accuracy_comparison_final.pdf', bbox_inches='tight')
print(f"✓ Saved to {output_dir / 'figure1_accuracy_comparison_final.png/pdf'}")
plt.close()

# ============================================================================
# FIGURE 2: Training Curves (ACTUAL DATA)
# ============================================================================

print("\n[FIGURE 2] Generating training curves (actual results)...")

fig, ax = plt.subplots(figsize=(12, 7))
colors = {'l1': '#3498db', 'l2': '#e74c3c', 'variance': '#f39c12', 'orthogonality': '#2ecc71'}
color_labels = {'l1': 'L1', 'l2': 'L2', 'variance': 'Variance', 'orthogonality': 'Orthogonality'}

max_epochs = 0
for method in methods:
    test_accs = results[method]['training_history']['test_accuracies']
    epochs = range(1, len(test_accs) + 1)
    ax.plot(epochs, test_accs, marker='o', linewidth=2.5,
            label=color_labels[method], color=colors[method], markersize=6)
    if len(test_accs) > max_epochs:
        max_epochs = len(test_accs)

ax.set_xlabel('Fine-tuning Epoch', fontweight='bold')
ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax.set_title('Fine-tuning Training Curves for All Methods', fontweight='bold', fontsize=16)
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
ax.set_xticks(range(1, max_epochs + 1))

plt.tight_layout()
plt.savefig(output_dir / 'figure2_training_curves_final.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure2_training_curves_final.pdf', bbox_inches='tight')
print(f"✓ Saved to {output_dir / 'figure2_training_curves_final.png/pdf'}")
plt.close()

# ============================================================================
# FIGURE 3: Accuracy Recovery (ACTUAL DATA)
# ============================================================================

print("\n[FIGURE 3] Generating accuracy recovery visualization...")

fig, ax = plt.subplots(figsize=(10, 7))

for method, label in zip(methods, method_labels):
    stages = ['Original', 'After Pruning', 'After Fine-tuning']
    accuracies = [
        results[method]['original_accuracy'],
        results[method]['after_pruning_accuracy'],
        results[method]['best_accuracy']
    ]
    ax.plot(stages, accuracies, marker='o', linewidth=2.5, markersize=8,
            label=label, color=colors[method])

ax.set_ylabel('Accuracy (%)', fontweight='bold')
ax.set_title('Accuracy Recovery Through Fine-tuning', fontweight='bold', fontsize=16)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'figure3_accuracy_recovery_final.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure3_accuracy_recovery_final.pdf', bbox_inches='tight')
print(f"✓ Saved to {output_dir / 'figure3_accuracy_recovery_final.png/pdf'}")
plt.close()

# ============================================================================
# FIGURE 4: Method Comparison Heatmap (ACTUAL DATA)
# ============================================================================

print("\n[FIGURE 4] Generating method comparison heatmap...")

fig, ax = plt.subplots(figsize=(10, 6))

metrics = ['After Pruning\nAccuracy', 'After Fine-tuning\nAccuracy', 
           'Accuracy\nRecovery', 'Final vs\nOriginal']
heatmap_data = []

for method in methods:
    row = [
        results[method]['after_pruning_accuracy'],
        results[method]['best_accuracy'],
        results[method]['accuracy_recovery'],
        results[method]['final_vs_original']
    ]
    heatmap_data.append(row)

heatmap_array = np.array(heatmap_data)

im = ax.imshow(heatmap_array, cmap='RdYlGn', aspect='auto')

ax.set_xticks(np.arange(len(metrics)))
ax.set_yticks(np.arange(len(method_labels)))
ax.set_xticklabels(metrics)
ax.set_yticklabels(method_labels)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Value (%)', rotation=270, labelpad=20, fontweight='bold')

for i in range(len(method_labels)):
    for j in range(len(metrics)):
        text = ax.text(j, i, f'{heatmap_array[i, j]:.2f}',
                      ha="center", va="center", color="black", fontsize=11, fontweight='bold')

ax.set_title('Pruning Methods Performance Comparison', fontweight='bold', fontsize=16, pad=20)

plt.tight_layout()
plt.savefig(output_dir / 'figure4_method_heatmap_final.png', dpi=300, bbox_inches='tight')
plt.savefig(output_dir / 'figure4_method_heatmap_final.pdf', bbox_inches='tight')
print(f"✓ Saved to {output_dir / 'figure4_method_heatmap_final.png/pdf'}")
plt.close()

# ============================================================================
# Summary
# ============================================================================

print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)

print(f"\n{'Method':<15} {'After Prune':<12} {'Best FT':<12} {'Recovery':<12}")
print("-" * 70)
for method, label in zip(methods, method_labels):
    print(f"{label:<15} {results[method]['after_pruning_accuracy']:<12.2f}% "
          f"{results[method]['best_accuracy']:<12.2f}% "
          f"+{results[method]['accuracy_recovery']:<11.2f}%")

print(f"\n{'='*70}")
print("All figures and tables generated with actual evaluation results!")
print(f"{'='*70}\n")
