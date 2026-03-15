import torch.nn as nn
import torch


class PokemonClipClassifier(nn.Module):
    def __init__(self, clip_model, num_types=18):
        super().__init__()
        self.image_encoder = clip_model.visual

        ## 冻结前十层
        for param in self.image_encoder.parameters():
            param.requires_grad = False

        for param in self.image_encoder.transformer.resblocks[-2:].parameters():
            param.requires_grad = True

        ## 修改最后两层和头
        for param in self.image_encoder.ln_post.parameters():
            param.requires_grad = True

        feature_dim = clip_model.visual.output_dim
        self.classifier = nn.Linear(feature_dim, num_types)


        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, images):
        with torch.set_grad_enabled(True):
            features = self.image_encoder(images)

        logits = self.classifier(features.float())
        return logits