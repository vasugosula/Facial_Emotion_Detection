"""Multimodal EMOTIC model: person CNN + context CNN + landmark MLP, CBAM attention, fusion, two heads."""
import torch
import torch.nn as nn
import torchvision.models as tvm

from common import LM_DIM, NUM_EMOTIONS


# ----------------------------------------------------------------------------------
# Attention (CBAM: channel attention followed by spatial attention)
# ----------------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels))

    def forward(self, x):
        avg = self.mlp(x.mean(dim=(2, 3)))
        mx = self.mlp(x.amax(dim=(2, 3)))
        return torch.sigmoid(avg + mx)[:, :, None, None]           # (B, C, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        desc = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(desc))                       # (B, 1, H, W)


class CBAM(nn.Module):
    """Returns the re-weighted feature map AND the spatial attention map (for visualisation)."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = x * self.channel(x)
        attn = self.spatial(x)
        return x * attn, attn


# ----------------------------------------------------------------------------------
# Backbone
# ----------------------------------------------------------------------------------
def make_backbone(name="resnet18", pretrained=True):
    if name == "resnet18":
        w = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.resnet18(weights=w)
    elif name == "resnet50":
        w = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = tvm.resnet50(weights=w)
    else:
        raise ValueError(f"Unsupported backbone: {name}")
    dim = net.fc.in_features
    body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3, net.layer4)   # -> (B, dim, 7, 7)
    return body, dim


class Branch(nn.Module):
    """CNN branch: feature map -> (optional CBAM) -> global average pooling -> vector."""
    def __init__(self, backbone, pretrained, use_attention):
        super().__init__()
        self.body, self.dim = make_backbone(backbone, pretrained)
        self.attn = CBAM(self.dim) if use_attention else None

    def forward(self, x):
        fmap = self.body(x)
        attn_map = None
        if self.attn is not None:
            fmap, attn_map = self.attn(fmap)
        return fmap.mean(dim=(2, 3)), attn_map


# ----------------------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------------------
class EmoticNet(nn.Module):
    def __init__(self, use_context=True, use_landmarks=True, use_attention=True,
                 backbone="resnet18", hidden=512, dropout=0.3, pretrained=True,
                 freeze_bn=True):
        super().__init__()
        self.use_context, self.use_landmarks, self.use_attention = use_context, use_landmarks, use_attention
        self.freeze_bn = freeze_bn

        self.person = Branch(backbone, pretrained, use_attention)
        fused = self.person.dim
        if use_context:
            self.context = Branch(backbone, pretrained, use_attention)
            fused += self.context.dim
        if use_landmarks:
            # input = 136 landmark values + 1 face-detected flag; zeros + flag 0 when no face was found
            self.landmark = nn.Sequential(
                nn.Linear(LM_DIM + 1, 256), nn.ReLU(inplace=True), nn.Dropout(0.1),
                nn.Linear(256, 128), nn.ReLU(inplace=True))
            fused += 128

        self.fusion = nn.Sequential(nn.Linear(fused, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.emotion_head = nn.Linear(hidden, NUM_EMOTIONS)            # 26 logits (sigmoid at inference)
        self.vad_head = nn.Linear(hidden, 3)                           # sigmoid -> [0,1] (rescaled to 1-10 later)

    def config(self):
        return dict(use_context=self.use_context, use_landmarks=self.use_landmarks,
                    use_attention=self.use_attention, backbone=self._backbone_name,
                    hidden=self.fusion[0].out_features, dropout=self.fusion[2].p)

    _backbone_name = "resnet18"

    def train(self, mode=True):
        """With tiny batches, BatchNorm statistics are noisy -> keep backbone BN layers in eval mode."""
        super().train(mode)
        if mode and self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, person, context=None, lm=None, face=None, return_attn=False):
        feats = []
        f, person_attn = self.person(person)
        feats.append(f)
        if self.use_context:
            f, _ = self.context(context)
            feats.append(f)
        if self.use_landmarks:
            feats.append(self.landmark(torch.cat([lm, face.view(-1, 1)], dim=1)))
        z = self.fusion(torch.cat(feats, dim=1))
        out = dict(emotion_logits=self.emotion_head(z), vad=torch.sigmoid(self.vad_head(z)))
        if return_attn:
            out["person_attention"] = person_attn
        return out

    def param_groups(self, lr_backbone, lr_head):
        backbone = [p for n, p in self.named_parameters() if ".body." in f".{n}"]
        ids = {id(p) for p in backbone}
        head = [p for p in self.parameters() if id(p) not in ids]
        return [dict(params=backbone, lr=lr_backbone), dict(params=head, lr=lr_head)]


def build_model(use_context=True, use_landmarks=True, use_attention=True, backbone="resnet18",
                hidden=512, dropout=0.3, pretrained=True):
    m = EmoticNet(use_context, use_landmarks, use_attention, backbone, hidden, dropout, pretrained)
    m._backbone_name = backbone
    return m
