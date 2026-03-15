import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import f1_score, hamming_loss
import logging
import config
import dataset
from model import PokemonClipClassifier
import enviroment
import numpy as np
from heat_map import plot_heatmaps
from metric_logger import MetricLogger
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)


def should_plot_heatmap(epoch, total_epochs):
    if epoch == 0 or epoch == total_epochs - 1:
        return True
    if epoch < 10:
        return (epoch + 1) % 2 == 0
    if epoch < 40:
        return (epoch + 1) % 5 == 0
    return (epoch + 1) % 2 == 0


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []

    for batch_idx, (images, targets) in enumerate(dataloader):
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        grad_norm = model.classifier.weight.grad.norm().item()
        if batch_idx == 0:  ## 每轮第一个batch打印
            logging.info(f"分类层梯度范数: {grad_norm:.6f} （正常值: 1e-3 ~ 1e-1）")
        if grad_norm < 1e-7:
            logging.warning(f"第{batch_idx}个batch梯度范数过小: {grad_norm:.2e}")

        optimizer.step()
        total_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs > 0.1).float()
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    accuracy = (all_preds == all_targets).mean(axis=1).mean()

    return total_loss / len(dataloader), accuracy


def validate(model, dataloader, criterion, device, epoch):
    model.eval()
    total_loss = 0
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for images, targets in dataloader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)

            loss = criterion(logits, targets)
            total_loss += loss.item()

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    # preds = (np.array(all_probs) > 0.5).astype(int)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    ## 强制正样本：每个样本至少保留概率最高的2个类别
    for i in range(len(all_probs)):
        top2_indices = np.argsort(all_probs[i])[-2:]  ## 取概率最高的2个
        all_probs[i, top2_indices] = 1.0  ## 强制设为1

    preds = (all_probs > 0.1).astype(int)

    f1_macro = f1_score(all_targets, preds, average='macro', zero_division=0)
    hamming_score = 1 - hamming_loss(all_targets, preds)
    sample_acc = (preds == all_targets).mean(axis=1).mean()

    ## 动态频率绘制热力图
    if should_plot_heatmap(epoch, config.EPOCHS):
        save_path = plot_heatmaps(
            predictions = np.array(all_probs),
            targets = np.array(all_targets),
            types = config.TYPES,
            epoch = epoch,
            save_dir = "../results/heatmaps"
        )
        if save_path:
            logging.info(f"Heatmap saved: {save_path}")

    return avg_loss, f1_macro, hamming_score, all_targets, preds, sample_acc



def train():
    config.MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("正在计算类别权重...")
    df = pd.read_csv(config.CSV_OUTPUT)

    type_counts = {}
    for t in config.TYPES:
        count = ((df['Type1'] == t) | (df['Type2'].fillna('') == t)).sum()
        type_counts[t] = count

    total_samples = len(df)
    weights = []
    for t in config.TYPES:
        count = type_counts[t]
        if count == 0:
            weight = 1.0
        else:
            weight = total_samples / (len(config.TYPES) * count)  # 平衡权重
        weights.append(weight)
        logging.info(f"  {t}: {count}个样本, 权重={weight:.2f}")

    class_weights = torch.tensor(weights, device=config.DEVICE)

    dataset2 = dataset.PokemonMultiLabelDataset(
        csv_path = config.CSV_OUTPUT,
        image_root = config.IMAGE_ROOT,
        transform = enviroment.preprocess
    )

    val_size = int(config.VAL_SPLIT * len(dataset2))
    train_dataset, val_dataset = random_split(dataset2, [len(dataset2) - val_size, val_size], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    model = PokemonClipClassifier(enviroment.clip_model, num_types=len(config.TYPES)).to(config.DEVICE)
    # model = model.to(config.DEVICE)

    # criterion = nn.BCEWithLogitsLoss()
    # optimizer = torch.optim.Adam(model.classifier.parameters(), lr=config.LR)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=config.LR, weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    logger = MetricLogger()

    ## 训练循环
    best_f1 = 0
    no_improve_epochs = 0

    for epoch in range(config.EPOCHS):
        logging.info(f"\nEpoch {epoch + 1}/{config.EPOCHS}")

        ## 训练
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
        logging.info(f"  Train Loss: {train_loss:.4f}, Train Sample-Acc: {train_acc:.4f}")

        ## 验证
        val_loss, val_f1, val_hamming, all_targets, preds, val_acc = validate(model, val_loader, criterion, config.DEVICE, epoch)
        logging.info(f" Val Loss: {val_loss:.4f}, F1-macro: {val_f1:.4f}, Hamming-Score: {val_hamming:.4f}, Val Acc: {val_acc:.4f}")

        logger.add_epoch(epoch, train_acc, val_acc, train_loss, val_loss)

        scheduler.step(val_f1)

        ## 保存最佳模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve_epochs = 0
            save_path = config.MODEL_SAVE_DIR / f"best_model_f1_{best_f1:.4f}.pth"
            torch.save(model.state_dict(), str(save_path))
            logging.info(f"Saved best model to {save_path}")
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= config.PATIENCE and epoch >= 15:
            logging.info(f"Early stopping triggered after {epoch + 1} epochs")
            break

        if (epoch + 1) % 5 == 0:
            f1_per_class = f1_score(all_targets, preds, average=None)
            low_f1_classes = [(config.TYPES[i], f1) for i, f1 in enumerate(f1_per_class) if f1 < 0.3]
            if low_f1_classes:
                logging.info(f"低F1类别: {low_f1_classes}")

    logging.info("Generating training curves...")
    trend_path = logger.plot_trends(save_path="../results/metrics/training_curves.png")
    if trend_path:
        logging.info(f"Training curves saved to {trend_path}")

    best_epoch, best_val_acc = logger.get_best_epoch('val_acc')
    logging.info(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch + 1}")


if __name__ == "__main__":
    train()