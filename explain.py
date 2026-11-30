import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from torchvision.datasets import MNIST

from model import CNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--steps', type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    output = Path('results')
    output.mkdir(exist_ok=True)

    checkpoint = torch.load('checkpoints/cnn.pt', map_location='cpu', weights_only=True)
    model = CNN()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    data = MNIST(args.data_root, train=False, download=True)
    all_images = data.data.unsqueeze(1).float() / 255
    with torch.no_grad():
        all_predictions = torch.cat([model(x).argmax(1) for x in all_images.split(256)])
    full_correct = int((all_predictions == data.targets).sum())

    indices = torch.cat([torch.where(data.targets == digit)[0][:100] for digit in range(10)])
    images = all_images[indices]
    labels = data.targets[indices]
    targets = all_predictions[indices]
    foreground = images.flatten(1) > 0
    torch.manual_seed(123)
    random_model = CNN().eval()
    trained_maps = {'Saliency': [], 'Integrated Gradients': []}
    random_maps = {'Saliency': [], 'Integrated Gradients': []}
    for start in range(0, len(images), 64):
        x = images[start:start + 64]
        target = targets[start:start + 64]
        for net, storage in ((model, trained_maps), (random_model, random_maps)):
            saliency, ig = attributions(net, x, target, args.steps)
            storage['Saliency'].append(saliency)
            storage['Integrated Gradients'].append(ig.abs())
        print(f'Attributions: {min(start + 64, len(images))}/{len(images)}', flush=True)
    trained_maps = {name: torch.cat(parts) for name, parts in trained_maps.items()}
    random_maps = {name: torch.cat(parts) for name, parts in random_maps.items()}

    correlations = []
    for i in range(len(images)):
        row = {
            'test_index': int(indices[i]), 'label': int(labels[i]),
            'prediction': int(targets[i]),
        }
        for name in trained_maps:
            mask = foreground[i].numpy()
            before = trained_maps[name][i].flatten().numpy()[mask]
            after = random_maps[name][i].flatten().numpy()[mask]
            row[name] = float(spearmanr(before, after).statistic)
        correlations.append(row)
    write_csv(output / 'randomization.csv', correlations)

    generator = torch.Generator().manual_seed(42)
    rankings = {
        **{name: value.flatten(1) for name, value in trained_maps.items()},
        'Random': torch.rand(foreground.shape, generator=generator),
    }
    fractions = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    rows = []
    for name, scores in rankings.items():
        order = scores.masked_fill(~foreground, -torch.inf).argsort(1, descending=True)
        # Per-pixel ranks let one mask select each image's removal budget.
        ranks = order.argsort(1)
        for fraction in fractions:
            counts = (foreground.sum(1) * fraction).round().long()
            remove = ranks < counts[:, None]
            altered = images.flatten(1).masked_fill(remove, 0).reshape_as(images)
            with torch.no_grad():
                logits = torch.cat([model(x) for x in altered.split(256)])
                predictions = logits.argmax(1)
            rows.append({
                'method': name, 'fraction_removed': fraction, 'images': len(images),
                'correct': int((predictions == labels).sum()),
                'accuracy': float((predictions == labels).float().mean()),
            })
        print(f'Deletion completed: {name}', flush=True)
    write_csv(output / 'deletion.csv', rows)

    summary = {
        'training_images': checkpoint['training_examples'],
        'validation_images': checkpoint['validation_examples'],
        'training_seed': checkpoint['seed'], 'selected_epoch': checkpoint['epoch'],
        'parameters': sum(p.numel() for p in model.parameters()),
        'full_test_images': len(data), 'full_test_correct': full_correct,
        'analysis_images': len(images), 'analysis_correct': int((targets == labels).sum()),
        'ig_steps': args.steps,
        'random_deletion_seed': 42, 'random_model_seed': 123,
        'mean_rank_correlation': {
            name: float(np.mean([row[name] for row in correlations])) for name in trained_maps
        },
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    make_figures(images, labels, targets, trained_maps, random_maps, foreground, rows, output)
    print(json.dumps(summary, indent=2), flush=True)


def attributions(model, images, targets, steps):
    saliency = gradient(model, images, targets).abs()
    total = torch.zeros_like(images)
    for step in range(steps):
        alpha = (step + 0.5) / steps
        total += gradient(model, images * alpha, targets)
    return saliency, images * total / steps


def gradient(model, images, targets):
    x = images.detach().clone().requires_grad_(True)
    scores = model(x).gather(1, targets[:, None]).sum()
    return torch.autograd.grad(scores, x)[0].detach()


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def make_figures(images, labels, targets, trained, randomized, foreground, rows, output):
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'Saliency': '#2674ad', 'Integrated Gradients': '#d56721', 'Random': '#858585'}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, color in colors.items():
        points = [r for r in rows if r['method'] == name]
        ax.plot(
            [r['fraction_removed'] * 100 for r in points],
            [r['correct'] / r['images'] * 100 for r in points],
            label=name, color=color, marker='o', linewidth=2,
        )
    ax.set_xlabel('Nonzero pixels removed per image (%)')
    ax.set_ylabel('Accuracy on 1,000 test images (%)')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103)
    ax.grid(axis='y', alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / 'deletion.png', dpi=180)
    plt.close(fig)

    selected = [300, 500, 800]
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    titles = ['Original', 'Saliency', 'Integrated Gradients', 'IG top 20% removed']
    for row, i in enumerate(selected):
        ig = trained['Integrated Gradients'][i].flatten()
        order = ig.masked_fill(~foreground[i], -torch.inf).argsort(descending=True)
        count = int((foreground[i].sum() * 0.2).round())
        altered = images[i].flatten().clone()
        altered[order[:count]] = 0
        panels = [
            images[i].squeeze(),
            trained['Saliency'][i].squeeze() * foreground[i].reshape(28, 28),
            trained['Integrated Gradients'][i].squeeze(), altered.reshape(28, 28),
        ]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel, cmap='gray' if col in (0, 3) else 'magma')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
            if col == 0:
                ax.set_ylabel(f'Digit {int(labels[i])}\nPredicted {int(targets[i])}', fontsize=10)
    fig.tight_layout()
    fig.savefig(output / 'examples.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(8, 4.2))
    titles = ['Trained saliency', 'Random weights\nsaliency', 'Trained IG', 'Random weights\nIG']
    for row, i in enumerate([300, 800]):
        panels = [
            trained['Saliency'][i], randomized['Saliency'][i],
            trained['Integrated Gradients'][i], randomized['Integrated Gradients'][i],
        ]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel.squeeze() * foreground[i].reshape(28, 28), cmap='magma')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
            if col == 0:
                ax.set_ylabel(f'Digit {int(labels[i])}', fontsize=10)
    fig.tight_layout()
    fig.savefig(output / 'randomization.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
