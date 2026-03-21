# brain_age/model.py
from monai.networks.nets import DenseNet

def build_densenet169(dropout: float = 0.0):
    return DenseNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        init_features=64,
        growth_rate=32,
        block_config=(6, 12, 32, 32),
        bn_size=4,
        norm="instance",
        dropout_prob=float(dropout),
        act=("relu", {"inplace": True}),
    )
