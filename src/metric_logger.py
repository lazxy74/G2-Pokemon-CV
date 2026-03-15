import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple


class MetricLogger:
    def __init__(self):
        self.epochs: List[int] = []
        self.metrics = {
            'train_acc': [], 'val_acc': [],
            'train_loss': [], 'val_loss': []
        }

    def add_epoch(self, epoch: int, train_acc: float, val_acc: float,
                  train_loss: float, val_loss: float):
        self.epochs.append(epoch)
        self.metrics['train_acc'].append(train_acc)
        self.metrics['val_acc'].append(val_acc)
        self.metrics['train_loss'].append(train_loss)
        self.metrics['val_loss'].append(val_loss)

    def plot_trends(self, save_path: str = None) -> Optional[str]:
        if not self.epochs:
            print("Warning: No data to plot")
            return None

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(self.epochs, self.metrics['train_acc'], 'r-o', label='Train Acc', linewidth=2)
        ax1.plot(self.epochs, self.metrics['val_acc'], 'b-o', label='Val Acc', linewidth=2)
        ax1.set_title('Accuracy', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax1.set_ylim(0, 1)

        ## 损失
        ax2.plot(self.epochs, self.metrics['train_loss'], 'r-o', label='Train Loss', linewidth=2)
        ax2.plot(self.epochs, self.metrics['val_loss'], 'b-o', label='Val Loss', linewidth=2)
        ax2.set_title('Loss', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            return save_path
        else:
            plt.show()
        return None

    def get_best_epoch(self, metric='val_acc') -> Tuple[int, float]:
        values = self.metrics[metric]
        if not values:
            return -1, 0.0
        best_idx = np.argmax(values)
        return self.epochs[best_idx], values[best_idx]