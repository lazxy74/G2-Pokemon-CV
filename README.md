# Pokemon CV - Multi-label Type Classification with CLIP

This project is the final assignment for the G2 Introduction to Data Science course. 

This project uses a **CLIP image encoder** to classify Pokémon into one or more types (multi-label classification across 18 types).

The model is based on:
- `open_clip` model: `ViT-B-32`
- pretrained weights: `openai`

## Dataset

All images and type labels are from this Kaggle dataset:

- https://www.kaggle.com/datasets/vishalsubbiah/pokemon-images-and-types

## Workflow

### 1) Create augmented images

```powershell
python src/ex_images.py
```

### 2) Prepare multi-label CSV and type folders

```powershell
python src/classify_type+pre-processing_data.py
```

### 3) Train the CLIP-based classifier

```powershell
python src/trainning.py
```

## Problems 

This project still have much problems, after training the model, the accuracy is very low, and the loss is very high. I think the main problem is that the dataset is too small, and the model is too complex. 

Another problem is after i modify the code many times, some errors occurred in the classification and repplication sections——for instance, the enhancedd images were not properly assigned to the traning. However, because the modififcations were too chaotic, the original version that barely works is lost, and didnt saved as backup.Therefore, this code is not the complete version.
