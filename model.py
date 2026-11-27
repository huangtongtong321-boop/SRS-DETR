from pathlib import Path
import yaml
from src.nn.backbone.presnet import PResNet
from src.zoo.rtdetr.rtdetr import RTDETR
from src.zoo.rtdetr.hybrid_encoder import SRSEncoder
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
from src.zoo.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor
from src.zoo.rtdetr.matcher import HungarianMatcher
from src.zoo.rtdetr.srs_criterion import SRSCriterion


def build_model(config='configs/srs_levir.yaml'):
    if not isinstance(config, dict):
        with open(Path(config), encoding='utf-8') as f:
            config = yaml.safe_load(f)
    config = dict(config)
    depth = config.get('backbone_depth', 18)
    channels = [128, 256, 512] if depth in (18, 34) else [512, 1024, 2048]
    hidden = config.get('hidden_dim', 256)
    classes = config['num_classes']
    backbone = PResNet(depth=depth, variant='d', return_idx=[1, 2, 3],
                       freeze_at=-1, freeze_norm=False, pretrained=False)
    encoder = SRSEncoder(in_channels=channels, hidden_dim=hidden,
                         expansion=.5 if depth in (18, 34) else 1.,
                         **config.get('encoder', {}))
    decoder = RTDETRTransformer(num_classes=classes, hidden_dim=hidden,
        feat_channels=[hidden]*3, feat_strides=[8, 16, 32], num_levels=3,
        num_queries=config.get('num_queries', 300),
        num_decoder_layers=config.get('decoder_layers', 3),
        num_denoising=config.get('num_denoising', 100), eval_spatial_size=None)
    model = RTDETR(backbone, encoder, decoder, multi_scale=None)
    matcher = HungarianMatcher(weight_dict={'cost_class':2, 'cost_bbox':5, 'cost_giou':2},
                                use_focal_loss=True, alpha=.25, gamma=2.)
    criterion = SRSCriterion(matcher, classes, config['image_size'], **config.get('loss', {}))
    postprocessor = RTDETRPostProcessor(num_classes=classes,
        num_top_queries=min(300, config.get('num_queries', 300)), remap_mscoco_category=False)
    return model, criterion, postprocessor
