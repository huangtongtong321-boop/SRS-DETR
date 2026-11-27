import torch.distributed as tdist


def is_dist_available_and_initialized():
    return tdist.is_available() and tdist.is_initialized()


def get_world_size():
    return tdist.get_world_size() if is_dist_available_and_initialized() else 1
