"""
nafnet_faithful.py -- NAFNet re-implemented faithfully to the official code
(Chen, Chu, Zhang, Sun, "Simple Baselines for Image Restoration", ECCV 2022;
github.com/megvii-research/NAFNet, basicsr/models/archs/NAFNet_arch.py), adapted to 1 channel.

Added 15/11 after the implementation check of benchmark_all.NAFNetLite, which deviates from the paper:
  NAFNetLite: GroupNorm(1,C) (statistics over the whole image -> output depends on input size),
              no simplified channel attention (SCA), single scale, extra depthwise conv in the FFN.
This file follows the official code line by line:
  * LayerNorm2d: per-pixel normalisation over channels, learnable weight/bias (computed in float32)
  * NAFBlock: conv1x1 (c->2c) -> dw3x3 -> SimpleGate -> SCA (global avg-pool + conv1x1) -> conv1x1 (c->c),
              residual scaled by beta (init 0); FFN: LayerNorm -> conv1x1 (c->2c) -> SimpleGate -> conv1x1 (c->c),
              residual scaled by gamma (init 0); no dropout (drop_out_rate=0, as in the official configs)
  * U-shaped encoder-decoder: intro conv3x3, encoders + stride-2 conv downsampling, middle blocks,
    decoders with conv1x1 + PixelShuffle(2) upsampling, additive skips, ending conv3x3, global residual x + inp
  * check_image_size: zero-pad to a multiple of 2**len(enc_blk_nums), crop back
Only the width / block counts are reduced to fit the 6 GB GPU and the parameter range of the other models;
they are stated in the paper. SCA uses a global average pool by design (as in the official model).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        y = self.weight.float().view(1, -1, 1, 1) * y + self.bias.float().view(1, -1, 1, 1)
        return y.to(dt)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                 nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, padding=0, stride=1, groups=1, bias=True))
        self.sg = SimpleGate()
        ffn_channel = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(self, img_channel=1, width=16, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 8), dec_blk_nums=(1, 1, 1, 1)):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1, stride=1, groups=1, bias=True)
        self.encoders, self.decoders = nn.ModuleList(), nn.ModuleList()
        self.ups, self.downs = nn.ModuleList(), nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan = chan * 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan = chan // 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)
        x = self.intro(inp)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
        x = self.ending(x)
        x = x + inp
        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h))


CONFIGS = {
    # reduced versions of the official GoPro topology (width 32, enc [1,1,1,28], middle 1, dec [1,1,1,1])
    "nafnet_faithful":       dict(width=16, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 8), dec_blk_nums=(1, 1, 1, 1)),
    "nafnet_faithful_small": dict(width=8,  middle_blk_num=1, enc_blk_nums=(1, 1, 1, 1), dec_blk_nums=(1, 1, 1, 1)),
}


def build_nafnet_faithful(name):
    return NAFNet(img_channel=1, **CONFIGS[name])


if __name__ == "__main__":
    # self-test: parameter counts, shape, identity at init (beta=gamma=0 and zero-init absent -> output = inp + ending(...))
    for n in CONFIGS:
        m = build_nafnet_faithful(n).eval()
        p = sum(q.numel() for q in m.parameters())
        x = torch.rand(1, 1, 512, 640)
        with torch.no_grad():
            y = m(x)
            yt = m(x[:, :, :100, :130])
        print(f"{n}: {p/1e6:.3f} M params, out {tuple(y.shape)}, odd-size out {tuple(yt.shape)}")
        # per-pixel norm check: output of a block must not change when another region of the image changes
        blk = m.encoders[0][0]
        f = torch.randn(1, blk.conv1.in_channels, 32, 32)
        g = f.clone(); g[:, :, :, 16:] *= 10
        with torch.no_grad():
            d = (blk.norm1(f)[:, :, :, :16] - blk.norm1(g)[:, :, :, :16]).abs().max().item()
        print(f"  LayerNorm2d locality (must be 0): {d:.2e}")


# ---------------------------------------------------------------- TLC (official test-time local converter)
# Copied from megvii-research/NAFNet basicsr/models/archs/local_arch.py (AvgPool2d, non-fast path, replace_layers,
# Local_Base.convert); Chu et al. 2021, "Revisiting Global Statistics Aggregation for Improving Image Restoration".
# The official NAFNetLocal uses train_size=(1,3,256,256), base_size=1.5*train_size.  Here train_size = fine-tuning patch.
class TLCAvgPool2d(nn.Module):
    def __init__(self, base_size, train_size):
        super().__init__()
        self.kernel_size = None; self.base_size = base_size; self.train_size = train_size

    def forward(self, x):
        if self.kernel_size is None:
            bs = (self.base_size, self.base_size) if isinstance(self.base_size, int) else self.base_size
            self.kernel_size = [x.shape[2] * bs[0] // self.train_size[-2], x.shape[3] * bs[1] // self.train_size[-1]]
        if self.kernel_size[0] >= x.size(-2) and self.kernel_size[1] >= x.size(-1):
            return F.adaptive_avg_pool2d(x, 1)
        n, c, h, w = x.shape
        s = x.cumsum(dim=-1).cumsum_(dim=-2)
        s = F.pad(s, (1, 0, 1, 0))
        k1, k2 = min(h, self.kernel_size[0]), min(w, self.kernel_size[1])
        out = (s[:, :, k1:, k2:] + s[:, :, :-k1, :-k2] - s[:, :, :-k1, k2:] - s[:, :, k1:, :-k2]) / (k1 * k2)
        _h, _w = out.shape[2:]
        return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


def to_tlc(model, train_size=(1, 1, 128, 128), base_scale=1.5):
    base = (int(train_size[-2] * base_scale), int(train_size[-1] * base_scale))
    def rep(m):
        for n, ch in m.named_children():
            if len(list(ch.children())) > 0:
                rep(ch)
            if isinstance(ch, nn.AdaptiveAvgPool2d):
                setattr(m, n, TLCAvgPool2d(base, train_size))
    rep(model)
    p = next(model.parameters())
    with torch.no_grad():
        model(torch.rand(train_size, device=p.device, dtype=p.dtype))   # fixes kernel sizes per layer (official convert)
    return model
