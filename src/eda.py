# eda.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import config
from PIL import Image
import numpy as np


def analyze_dataset():
    """生成宝可梦数据集的完整探索报告"""
    print("🔍 开始数据探索分析...")

    df = pd.read_csv(config.CSV_OUTPUT)
    results_dir = Path(config.DATA_ROOT) / "eda_results"
    results_dir.mkdir(exist_ok=True)

    # 1. 标签分布统计
    print("\n" + "=" * 50)
    print("📊 标签分布分析")
    print("=" * 50)

    # Type1分布
    type1_counts = df['Type1'].value_counts()
    print("\nType1分布：")
    print(type1_counts)

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    sns.barplot(x=type1_counts.index, y=type1_counts.values, palette='viridis')
    plt.title('Type1 类别分布', fontsize=14)
    plt.xticks(rotation=45)
    plt.ylabel('样本数量')

    # 多标签数量分布
    plt.subplot(1, 2, 2)
    df['num_types'] = df['Labels'].apply(lambda x: len([t for t in x.split(',') if t]))
    sns.countplot(data=df, x='num_types', palette='magma')
    plt.title('每个宝可梦的类型数量', fontsize=14)
    plt.xlabel('类型数量')
    plt.ylabel('样本数')

    plt.tight_layout()
    plt.savefig(results_dir / 'type_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✅ 分布图已保存: {results_dir / 'type_distribution.png'}")

    # 2. 类别共现矩阵（关键！）
    print("\n" + "=" * 50)
    print("🔗 类型共现分析")
    print("=" * 50)

    from sklearn.preprocessing import MultiLabelBinarizer
    mlb = MultiLabelBinarizer(classes=config.TYPES)
    type_matrix = mlb.fit_transform(df['Labels'].str.split(','))

    cooccurrence = pd.DataFrame(
        type_matrix.T @ type_matrix,
        index=config.TYPES,
        columns=config.TYPES
    )

    # 移除对角线（自身共现）
    np.fill_diagonal(cooccurrence.values, 0)

    print("\n最常一起出现的类型对：")
    pairs = []
    for i, t1 in enumerate(config.TYPES):
        for j, t2 in enumerate(config.TYPES):
            if i < j and cooccurrence.loc[t1, t2] > 0:
                pairs.append((t1, t2, cooccurrence.loc[t1, t2]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    for t1, t2, count in pairs[:10]:
        print(f"  {t1} + {t2}: {count}次")

    plt.figure(figsize=(12, 10))
    sns.heatmap(cooccurrence, annot=True, fmt='d', cmap='Blues', square=True)
    plt.title('类型共现矩阵（对角线为0）', fontsize=16)
    plt.tight_layout()
    plt.savefig(results_dir / 'cooccurrence_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✅ 共现矩阵已保存: {results_dir / 'cooccurrence_matrix.png'}")

    # 3. 图像尺寸统计
    print("\n" + "=" * 50)
    print("🖼️ 图像尺寸分析")
    print("=" * 50)

    sizes = []
    for img_path in Path(config.IMAGE_ROOT).rglob("*.png"):
        try:
            with Image.open(img_path) as img:
                sizes.append(img.size)
        except:
            print(f"⚠️ 无法读取: {img_path}")

    if sizes:
        widths, heights = zip(*sizes)
        print(f"  宽度范围: {min(widths)} - {max(widths)} px")
        print(f"  高度范围: {min(heights)} - {max(heights)} px")
        print(f"  平均尺寸: {np.mean(widths):.0f} x {np.mean(heights):.0f} px")
        print(f"  总图像数: {len(sizes)}")

    # 4. 生成文本报告
    report = f"""
📄 宝可梦数据集探索报告
========================
生成时间: {pd.Timestamp.now()}

📈 基本统计
-----------
样本总数: {len(df)}
类别数量: {len(config.TYPES)}
独特Type1: {df['Type1'].nunique()}
独特Type2: {df['Type2'].dropna().nunique()}

🏷️ 标签分布
-----------
单类型样本: {(df['num_types'] == 1).sum()} ({(df['num_types'] == 1).mean() * 100:.1f}%)
双类型样本: {(df['num_types'] == 2).sum()} ({(df['num_types'] == 2).mean() * 100:.1f}%)

📸 图像信息
----------
总图像数: {len(sizes)}
平均宽度: {np.mean(widths):.1f} px
平均高度: {np.mean(heights):.1f} px

⚠️ 注意事项
-----------
请检查Type2空值处理是否正确
建议观察共现矩阵中的强关联类型对
"""

    with open(results_dir / 'eda_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n✅ 文本报告已保存: {results_dir / 'eda_report.txt'}")
    print("\n🎉 数据探索完成！")


if __name__ == "__main__":
    analyze_dataset()