import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import List, Optional


plt.rcParams['font.family'] = 'serif'
sns.set_style("whitegrid")


def plot_heatmaps(
        predictions: np.ndarray,
        targets: np.ndarray,
        types: List[str],
        epoch: int,
        save_dir: str,
        max_samples: int = 50,
        seed: int = 42
) -> Optional[str]:

    assert predictions.shape == targets.shape, f"Shape mismatch: {predictions.shape} vs {targets.shape}"
    assert predictions.shape[1] == len(types), f"Types count mismatch: {predictions.shape[1]} vs {len(types)}"

    n_total = predictions.shape[0]
    if n_total == 0:
        print("Warning: Empty input data")
        return None

    ## 随机样本
    n_samples = min(max_samples, n_total)
    rng = np.random.RandomState(seed + epoch)

    if n_total <= max_samples:
        indices = np.arange(n_samples)
    else:
        indices = rng.choice(n_total, n_samples, replace=False)

    sampled_preds = predictions[indices]
    sampled_targets = targets[indices]

    ## 绘制图
    fig, axes = plt.subplots(2, 1, figsize=(14, 0.4 * n_samples),
                             sharex=True, gridspec_kw={'hspace': 0.15})

    ## 热力图
    for ax, data, title, cmap, label in zip(
            axes,
            [sampled_preds, sampled_targets],
            [f'Prediction Probabilities (Epoch {epoch})', 'True Labels'],
            ['Reds', 'Blues'],
            ['Predicted Probability', 'True Label']
    ):
        sns.heatmap(
            data,
            cmap=cmap,
            xticklabels=types,
            yticklabels=False,
            cbar_kws={'label': label},
            ax=ax,
            vmin=0,
            vmax=1
        )
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_ylabel('Samples', fontsize=10)

    axes[1].set_xlabel('Pokemon Types', fontsize=10)
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha='right', fontsize=9)

    ## 保存
    try:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        save_path = Path(save_dir) / f"heatmap_epoch_{epoch:03d}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return str(save_path)
    except Exception as e:
        print(f"Failed to save heatmap: {e}")
        plt.close(fig)
        return None
