from typing import Optional

from .encoder import Encoder
from .encoder_costvolume import EncoderCostVolume, EncoderCostVolumeCfg

ENCODERS = {
    "costvolume": EncoderCostVolume,
}

EncoderCfg = EncoderCostVolumeCfg


def get_encoder(cfg: EncoderCfg) -> tuple[Encoder, Optional[object]]:
    encoder = ENCODERS[cfg.name](cfg)
    # Keep visualization dependencies lazy: headless inference needs only the
    # encoder and should not import WandB/colorspacious.
    from .visualization.encoder_visualizer_costvolume import EncoderVisualizerCostVolume

    visualizer = EncoderVisualizerCostVolume(cfg.visualizer, encoder)
    return encoder, visualizer
