import open_clip
import config


def setup_clip_model():
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        config.MODEL_NAME, pretrained=config.PRETRAINED, quick_gelu=True
    )
    clip_model.to(config.DEVICE)
    clip_model.eval()
    return clip_model, preprocess

# 全局单例
clip_model, preprocess = setup_clip_model()