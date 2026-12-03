"""Model B: torchvision R(2+1)D-18, Kinetics-400 pretrained, new 12-class head.

Input is a ``(batch, 3, num_frames, 112, 112)`` clip.  The spatio-temporal
backbone is reused from Kinetics-400 and only the final fully-connected layer is
replaced with a fresh 12-class head.  Fine-tuning is two-stage (config
``VIDEO_TRAIN``): first train the head with the backbone frozen, then unfreeze
the last residual block (``layer4``) at a lower learning rate.

torchvision is imported lazily, so importing this module stays cheap and the
Kinetics weights are only downloaded when ``pretrained=True`` is actually used.
"""

from torch import nn

from FinalProject import config


def build_r2plus1d(num_classes=config.NUM_CLASSES, pretrained=True, freeze_backbone=True):
    """Build an R(2+1)D-18 with a fresh classification head.

    args:
        num_classes: size of the new output layer
        pretrained: load Kinetics-400 weights (downloaded on first use)
        freeze_backbone: freeze everything except the new head (stage 1)
    outputs:
        a torch module returning ``(batch, num_classes)`` logits
    """
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    # A fresh head is always trainable.
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def head_parameters(model):
    """The parameters of the classification head (stage-1 optimiser targets)."""
    return model.fc.parameters()


def unfreeze_last_block(model):
    """Unfreeze the last residual block (``layer4``) for stage-2 fine-tuning.

    args:
        model: a model from :func:`build_r2plus1d`
    outputs:
        the iterator of parameters that are now trainable (head + ``layer4``)
    """
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    return (parameter for parameter in model.parameters() if parameter.requires_grad)
