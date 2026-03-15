## 预处理.py
import pandas as pd
import shutil
import logging
from config import *


## 当日志级别在INFO及以上（比如WARNING,ERROR,CRITICAL）就会被记录
logging.basicConfig(level=logging.INFO, format="%(message)s")


def multilabel_csv():
    logging.info('loading...')
    df = pd.read_csv(CSV_INPUT)

    ## 处理type2里的空值
    df['Type2'] = df['Type2'].fillna('')
    df['Labels'] = df['Type1'] + df['Type2'].apply(lambda x: f",{x}" if x else '')

    df.to_csv(CSV_OUTPUT, index=False)
    logging.info("done!")
    return df


def classify_type1(df):
    logging.info("loading to classify type1...")

    CLASSIFY_OUTPUT.mkdir(parents=True, exist_ok=True)

    stats = {
        'original_images': 0,
        'ex_images': 0,
        'errors': []
    }
    name_type1 = dict(zip(df['Name'].str.lower(), df['Type1']))

    ## 先遍历文件夹再遍历里面的图片
    for i in IMAGE_FOLDERS:
        image_path = Path(IMAGE_ROOT) / i
        if not image_path.exists():
            logging.warning("can't find folder...")
            continue

        logging.info(f"正在处理文件夹: {i}")
        folder_img_count = 0

        for img in image_path.glob("*.png"):
            name = img.stem.split('_mod')[0].lower()

            if name not in name_type1:
                stats['errors'].append(f"cant find: {name}")
                continue

            type_folder = CLASSIFY_OUTPUT / name_type1[name]
            type_folder.mkdir(exist_ok=True)

            ## 可视化显示进度
            try:
                shutil.copy2(img, type_folder / img.name)
                if i == "Images":
                    stats['original_images'] += 1
                else:
                    stats['ex_images'] += 1
                folder_img_count += 1

            except Exception as e:
                stats['errors'].append(f"复制失败 {img.name}: {e}")
    ## 打印报告
    logging.info(f"原始图片处理: {stats['original_images']} 张")
    logging.info(f"增强图片处理: {stats['ex_images']} 张")
    logging.info(f"总计: {stats['original_images'] + stats['ex_images']} 张")
    logging.info(f"失败数量: {len(stats['errors'])}")


if __name__ == "__main__":
    df = multilabel_csv()
    classify_type1(df)