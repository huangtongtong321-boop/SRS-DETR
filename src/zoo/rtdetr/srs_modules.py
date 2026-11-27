import torch
from torch import nn
from torch.nn import functional as F


class DeformableFeatureAttention(nn.Module):

    def __init__(self, channels=256, heads=8, groups=4, stride=2, kernel_size=3):
        super().__init__()
        if channels % heads or channels % groups or heads % groups:
            raise ValueError('channels/heads/groups must divide evenly')
        self.channels, self.heads, self.groups = channels, heads, groups
        self.stride = stride
        gc = channels // groups

        self.offset_net = nn.Sequential(
            nn.Conv2d(gc, gc, kernel_size, stride, kernel_size // 2, groups=gc),
            nn.GELU(), nn.Conv2d(gc, 2, 1, bias=False))
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)


        self.relative_bias = nn.Sequential(nn.Linear(2, 32), nn.GELU(),
                                           nn.Linear(32, heads // groups))

    @staticmethod
    def grid(h, w, device, dtype):
        y = (torch.arange(h, device=device, dtype=dtype) + .5) * 2 / h - 1
        x = (torch.arange(w, device=device, dtype=dtype) + .5) * 2 / w - 1
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        return torch.stack((xx, yy), -1)

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x)
        offsets = self.offset_net(q.reshape(b * self.groups, c // self.groups, h, w))
        sh, sw = offsets.shape[-2:]
        reference = self.grid(sh, sw, x.device, x.dtype)

        unit = x.new_tensor((2 / sw, 2 / sh))
        positions = (reference + offsets.permute(0, 2, 3, 1).tanh() * unit).clamp(-1, 1)
        sampled = F.grid_sample(x.reshape(b*self.groups, c//self.groups, h, w),
                                positions, mode='bilinear', padding_mode='border',
                                align_corners=False).reshape(b, c, sh, sw)
        depth = c // self.heads
        q = q.reshape(b, self.heads, depth, h*w).transpose(-1, -2)
        k = self.k(sampled).reshape(b, self.heads, depth, sh*sw)
        v = self.v(sampled).reshape(b, self.heads, depth, sh*sw).transpose(-1, -2)
        scores = (q @ k) * depth ** -.5
        query_grid = self.grid(h, w, x.device, x.dtype).reshape(1, h*w, 1, 2)
        displacement = query_grid - positions.reshape(b*self.groups, 1, sh*sw, 2)
        bias = self.relative_bias(displacement).permute(0, 3, 1, 2)
        scores = scores + bias.reshape(b, self.heads, h*w, sh*sw)
        attention = scores.softmax(-1)
        out = (attention @ v).transpose(-1, -2).reshape(b, c, h, w)
        return self.out(out)


class DFC(nn.Module):
    def __init__(self, channels=256, heads=8, groups=4, stride=2,
                 dim_feedforward=1024, multiply_input=True):
        super().__init__()
        self.attention = DeformableFeatureAttention(channels, heads, groups, stride)
        self.norm1, self.norm2 = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Conv2d(channels, dim_feedforward, 1), nn.GELU(),
                                 nn.Conv2d(dim_feedforward, channels, 1))
        self.multiply_input = multiply_input

    @staticmethod
    def norm(x, layer):
        return layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        y = self.norm(x + self.attention(x), self.norm1)
        y = self.norm(y + self.ffn(y), self.norm2)

        return x * y if self.multiply_input else y


class DynamicUpsample(nn.Module):

    def __init__(self, channels, scale, groups=4):
        super().__init__()
        if channels % groups or scale < 1:
            raise ValueError('invalid dynamic upsample channels/scale/groups')
        self.scale, self.groups = scale, groups
        self.offset = nn.Conv2d(channels, 2 * groups * scale**2, 1)
        self.scope = nn.Conv2d(channels, 2 * groups * scale**2, 1, bias=False)
        nn.init.normal_(self.offset.weight, std=.001)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.scope.weight)
        a = (torch.arange(scale) - (scale-1)/2) / scale
        yy, xx = torch.meshgrid(a, a, indexing='ij')
        initial = torch.stack((xx, yy)).unsqueeze(1).repeat(1, groups, 1, 1)
        self.register_buffer('initial', initial.reshape(1, -1, 1, 1))

    def forward(self, x, target_size=None):
        b, c, h, w = x.shape
        offsets = .5 * self.scope(x).sigmoid() * self.offset(x) + self.initial
        offsets = offsets.reshape(b, 2, -1, h, w)
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype)+.5,
                                torch.arange(w, device=x.device, dtype=x.dtype)+.5,
                                indexing='ij')
        base = torch.stack((xx, yy)).reshape(1, 2, 1, h, w)
        unit = x.new_tensor((w, h)).reshape(1, 2, 1, 1, 1)
        coords = 2 * (base + offsets) / unit - 1
        coords = F.pixel_shuffle(coords.reshape(b, -1, h, w), self.scale)
        coords = coords.reshape(b, 2, self.groups, self.scale*h, self.scale*w)
        coords = coords.permute(0, 2, 3, 4, 1).reshape(b*self.groups, self.scale*h, self.scale*w, 2)
        y = F.grid_sample(x.reshape(b*self.groups, c//self.groups, h, w), coords,
                          mode='bilinear', align_corners=False, padding_mode='border')
        y = y.reshape(b, c, self.scale*h, self.scale*w)

        if target_size is not None and y.shape[-2:] != tuple(target_size):
            y = F.interpolate(y, size=target_size, mode='bilinear', align_corners=False)
        return y


class GaussianSmooth(nn.Module):

    def __init__(self, sigma=1., kernel_size=3):
        super().__init__()
        if sigma <= 0 or kernel_size % 2 != 1:
            raise ValueError('sigma must be positive and kernel size odd')
        a = torch.arange(kernel_size, dtype=torch.float32) - kernel_size//2
        yy, xx = torch.meshgrid(a, a, indexing='ij')
        kernel = torch.exp(-(xx.square()+yy.square())/(2*sigma**2))
        self.register_buffer('kernel', (kernel/kernel.sum())[None, None])
        self.pad = kernel_size//2

    def forward(self, x):
        c = x.shape[1]
        return F.conv2d(F.pad(x, (self.pad,)*4, mode='replicate'),
                        self.kernel.expand(c, 1, -1, -1), groups=c)


class DMSF(nn.Module):
    def __init__(self, channels=256, groups=4, gaussian=True, sigma=1., fusion='sequence'):
        super().__init__()
        if fusion not in ('sequence', 'sum'):
            raise ValueError('fusion must be sequence or sum')
        self.fusion = fusion
        self.smooth = GaussianSmooth(sigma) if gaussian else nn.Identity()
        self.projections = nn.ModuleList([nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU()) for _ in range(3)])
        self.up4 = DynamicUpsample(channels, 2, groups)
        self.up5 = DynamicUpsample(channels, 4, groups)

        self.conv3d = nn.Conv3d(channels, channels, (1, 1, 1))
        self.bn3d = nn.BatchNorm3d(channels)
        self.act = nn.LeakyReLU(.1)
        self.pool = nn.MaxPool3d((3, 1, 1) if fusion == 'sequence' else (1, 1, 1))

    def forward(self, features):
        s3, s4, s5 = [proj(self.smooth(x)) for proj, x in zip(self.projections, features)]
        s4 = self.up4(s4, s3.shape[-2:])
        s5 = self.up5(s5, s3.shape[-2:])

        z = torch.stack((s3, s4, s5), dim=2) if self.fusion == 'sequence' else (s3+s4+s5).unsqueeze(2)
        return self.pool(self.act(self.bn3d(self.conv3d(z)))).squeeze(2)
