import torch
from torch.nn import functional as F
from .rtdetr_criterion import SetCriterion
from .box_ops import box_cxcywh_to_xyxy, generalized_box_iou


def normalized_wasserstein_similarity(pred, target, constant, image_size):


    if constant <= 0:
        raise ValueError('NWD constant must be positive')
    h, w = image_size
    delta = (pred-target) * pred.new_tensor((w, h, w/2, h/2))

    distance = torch.linalg.vector_norm(delta, dim=-1)
    return torch.exp(-distance / constant)


def gwiou_loss(pred, target, image_size, r=.5, nwd_constant=12.8):
    if not 0 <= r <= 1:
        raise ValueError('GWIoU r must lie in [0,1]')
    giou = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(pred),
                                         box_cxcywh_to_xyxy(target)))
    nwd = normalized_wasserstein_similarity(pred, target, nwd_constant, image_size)
    return r * (1-giou) + (1-r) * (1-nwd)


class SRSCriterion(SetCriterion):
    def __init__(self, matcher, num_classes, image_size, r=.5, nwd_constant=12.8,
                 use_gwiou=True):
        super().__init__(matcher, {'loss_vfl':1., 'loss_bbox':5.,
                         'loss_gwiou' if use_gwiou else 'loss_giou':2.},
                         ['vfl', 'boxes'], alpha=.75, gamma=2., num_classes=num_classes)
        self.image_size = tuple(image_size)
        self.r, self.nwd_constant, self.use_gwiou = r, nwd_constant, use_gwiou

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        if not self.use_gwiou:
            return super().loss_boxes(outputs, targets, indices, num_boxes)
        idx = self._get_src_permutation_idx(indices)
        pred = outputs['pred_boxes'][idx]
        target = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], 0)
        loss = gwiou_loss(pred, target, self.image_size, self.r, self.nwd_constant)
        return {'loss_bbox': F.l1_loss(pred, target, reduction='sum') / num_boxes,
                'loss_gwiou': loss.sum() / num_boxes}
