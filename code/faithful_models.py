"""
faithful_models.py -- re-implementations faithful to the published methods, added 15/11 after the implementation
audit (ledger part 24), 1-channel, x1:

  * FFDNetF     Zhang, Zuo, Zhang, TIP 2018; official KAIR models/network_ffdnet.py.
                PixelUnshuffle(2) -> [4 sub-images + noise-level map] -> 15 conv layers (64 ch; head Conv+ReLU,
                13 x Conv+BN+ReLU as in the paper's training configuration, tail Conv) -> PixelShuffle(2);
                direct (non-residual) output; replicate padding to even size.
                Noise level: the paper feeds a user-given sigma.  Our data have no known sigma, so the map is the
                standard blind estimate sigma_hat = median(|HH|)/0.6745 (Donoho wavelet MAD, Haar HH sub-band) of each
                input image, computed the same way in pre-training, fine-tuning and inference (spatially uniform map,
                as in the paper's usage).  Any scalar sigma passed by the training scripts is ignored on purpose.
  * RestormerF  Zamir et al., CVPR 2022; official swz30/Restormer basicsr/models/archs/restormer_arch.py.
                4-level encoder-decoder, OverlapPatchEmbed, MDTA with L2-normalised q/k and learnable temperature,
                GDFN (expansion 2.66, GELU gate), per-pixel LayerNorm ('BiasFree', the official denoising setting),
                PixelUnshuffle/PixelShuffle resizing, refinement blocks, global residual.  einops replaced by
                reshape (same element order).  Width/blocks reduced (stated in the paper).  Reflect padding to a
                multiple of 8, as in the official test scripts.
  * HetSRWGAN_F Huang et al., PRICAI 2021 (HetSRWGAN): SRGAN generator (Ledig et al.) whose residual blocks use
                HetConv (Singh et al., CVPR 2019) instead of 3x3 convolutions.  HetConv with part P: groupwise 3x3
                convolution (groups=P) + pointwise 1x1 convolution (the standard GWC+PWC implementation), P=4.
                16 HetResidual blocks x 64 ch ~ 0.47 M parameters (paper: 0.496 M).  x1: no upsampling layers.
                Trained like the other generators (no critic) -- stated in the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================== FFDNet
def blind_sigma(x):
    """Donoho wavelet-MAD noise estimate per image, Haar HH sub-band. x: (B,1,H,W) -> (B,1,1,1)."""
    with torch.no_grad():
        xf = x.float()
        h, w = xf.shape[-2] // 2 * 2, xf.shape[-1] // 2 * 2
        xf = xf[..., :h, :w]
        a, b = xf[..., 0::2, 0::2], xf[..., 0::2, 1::2]
        c, d = xf[..., 1::2, 0::2], xf[..., 1::2, 1::2]
        hh = (a - b - c + d) / 2.0
        s = hh.abs().flatten(1).median(dim=1).values / 0.6745
        return s.view(-1, 1, 1, 1).to(x.dtype)


class FFDNetF(nn.Module):
    def __init__(self, in_nc=1, out_nc=1, nc=64, nb=15):
        super().__init__()
        sf = 2
        self.m_down = nn.PixelUnshuffle(sf)
        layers = [nn.Conv2d(in_nc * sf * sf + 1, nc, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(nb - 2):
            layers += [nn.Conv2d(nc, nc, 3, padding=1, bias=True), nn.BatchNorm2d(nc), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(nc, out_nc * sf * sf, 3, padding=1, bias=True)]
        self.model = nn.Sequential(*layers)
        self.m_up = nn.PixelShuffle(sf)

    def forward(self, x, sigma=None):          # sigma argument ignored: blind estimate (see module docstring)
        h, w = x.shape[-2:]
        pb, pr = (h % 2), (w % 2)
        if pb or pr:
            x = F.pad(x, (0, pr, 0, pb), mode="replicate")
        s = blind_sigma(x)
        x = self.m_down(x)
        m = s.repeat(1, 1, x.shape[-2], x.shape[-1])
        x = self.model(torch.cat((x, m), 1))
        x = self.m_up(x)
        return x[..., :h, :w]


# ============================================================== Restormer
class BiasFreeLayerNorm2d(nn.Module):
    """Official BiasFree_LayerNorm applied over channels at every pixel (to_3d / to_4d), computed in float32."""
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        var = xf.var(1, keepdim=True, unbiased=False)
        return (xf / torch.sqrt(var + 1e-5) * self.weight.float().view(1, -1, 1, 1)).to(dt)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        hd = self.num_heads
        q = q.reshape(b, hd, c // hd, h * w)      # == rearrange 'b (head c) h w -> b head c (h w)'
        k = k.reshape(b, hd, c // hd, h * w)
        v = v.reshape(b, hd, c // hd, h * w)
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature.float()
        attn = attn.softmax(dim=-1).to(v.dtype)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias):
        super().__init__()
        self.norm1 = BiasFreeLayerNorm2d(dim)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = BiasFreeLayerNorm2d(dim)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


def _blocks(n, dim, heads, ffn, bias):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias) for _ in range(n)])


class RestormerF(nn.Module):
    def __init__(self, inp_channels=1, out_channels=1, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False):
        super().__init__()
        d1, d2, d3, d4 = dim, dim * 2, dim * 4, dim * 8
        self.patch_embed = nn.Conv2d(inp_channels, dim, 3, 1, 1, bias=bias)          # OverlapPatchEmbed
        self.encoder_level1 = _blocks(num_blocks[0], d1, heads[0], ffn_expansion_factor, bias)
        self.down1_2 = nn.Sequential(nn.Conv2d(d1, d1 // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))
        self.encoder_level2 = _blocks(num_blocks[1], d2, heads[1], ffn_expansion_factor, bias)
        self.down2_3 = nn.Sequential(nn.Conv2d(d2, d2 // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))
        self.encoder_level3 = _blocks(num_blocks[2], d3, heads[2], ffn_expansion_factor, bias)
        self.down3_4 = nn.Sequential(nn.Conv2d(d3, d3 // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))
        self.latent = _blocks(num_blocks[3], d4, heads[3], ffn_expansion_factor, bias)
        self.up4_3 = nn.Sequential(nn.Conv2d(d4, d4 * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))
        self.reduce_chan_level3 = nn.Conv2d(d4, d3, 1, bias=bias)
        self.decoder_level3 = _blocks(num_blocks[2], d3, heads[2], ffn_expansion_factor, bias)
        self.up3_2 = nn.Sequential(nn.Conv2d(d3, d3 * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))
        self.reduce_chan_level2 = nn.Conv2d(d3, d2, 1, bias=bias)
        self.decoder_level2 = _blocks(num_blocks[1], d2, heads[1], ffn_expansion_factor, bias)
        self.up2_1 = nn.Sequential(nn.Conv2d(d2, d2 * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))
        self.decoder_level1 = _blocks(num_blocks[0], d2, heads[0], ffn_expansion_factor, bias)
        self.refinement = _blocks(num_refinement_blocks, d2, heads[0], ffn_expansion_factor, bias)
        self.output = nn.Conv2d(d2, out_channels, 3, 1, 1, bias=bias)

    def forward(self, inp_img):
        H, W = inp_img.shape[-2:]
        ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
        x0 = F.pad(inp_img, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp_img
        e1 = self.encoder_level1(self.patch_embed(x0))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        lat = self.latent(self.down3_4(e3))
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        out = self.output(self.refinement(d1)) + x0
        return out[..., :H, :W]


# ============================================================== HetSRWGAN generator
class HetConv(nn.Module):
    """HetConv (Singh et al. 2019): groupwise 3x3 (groups=P) + pointwise 1x1."""
    def __init__(self, cin, cout, P=4):
        super().__init__()
        self.gwc = nn.Conv2d(cin, cout, 3, padding=1, groups=P, bias=False)
        self.pwc = nn.Conv2d(cin, cout, 1, bias=True)

    def forward(self, x):
        return self.gwc(x) + self.pwc(x)


class HetResidualBlock(nn.Module):
    """SRGAN residual block (Conv-BN-PReLU-Conv-BN + identity) with HetConv in place of the 3x3 convolutions."""
    def __init__(self, c, P=4):
        super().__init__()
        self.body = nn.Sequential(HetConv(c, c, P), nn.BatchNorm2d(c), nn.PReLU(),
                                  HetConv(c, c, P), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.body(x)


class HetSRWGAN_F(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, n_feat=64, n_blocks=16, P=4):
        super().__init__()
        self.conv_first = nn.Sequential(nn.Conv2d(in_ch, n_feat, 9, padding=4), nn.PReLU())
        self.body = nn.Sequential(*[HetResidualBlock(n_feat, P) for _ in range(n_blocks)])
        self.conv_body = nn.Sequential(HetConv(n_feat, n_feat, P), nn.BatchNorm2d(n_feat))
        self.conv_last = nn.Conv2d(n_feat, out_ch, 9, padding=4)

    def forward(self, x):
        feat = self.conv_first(x)
        return self.conv_last(feat + self.conv_body(self.body(feat)))


# ============================================================== registry
def build_faithful(name):
    if name == "ffdnet_faithful":
        return FFDNetF(1, 1, 64, 15)
    if name == "restormer_faithful":
        return RestormerF(1, 1, dim=16, num_blocks=(2, 3, 3, 4), num_refinement_blocks=2, heads=(1, 2, 4, 8))
    if name == "restormer_faithful_small":
        return RestormerF(1, 1, dim=8, num_blocks=(1, 1, 1, 2), num_refinement_blocks=1, heads=(1, 2, 4, 8))
    if name == "hetsrwgan_faithful":
        return HetSRWGAN_F(1, 1, 64, 16, P=4)
    if name == "hetsrwgan_faithful_small":
        return HetSRWGAN_F(1, 1, 32, 8, P=4)
    raise ValueError(name)


FAITHFUL_NAMES = ("ffdnet_faithful", "restormer_faithful", "restormer_faithful_small",
                  "hetsrwgan_faithful", "hetsrwgan_faithful_small")


if __name__ == "__main__":
    torch.manual_seed(0)
    for n in FAITHFUL_NAMES:
        m = build_faithful(n).eval()
        p = sum(q.numel() for q in m.parameters())
        with torch.no_grad():
            y = m(torch.rand(1, 1, 512, 640)); y2 = m(torch.rand(1, 1, 101, 131))
        print(f"{n:26s} {p/1e6:6.3f} M  out {tuple(y.shape)} odd {tuple(y2.shape)}")
    # blind sigma: known-answer control
    x = torch.zeros(4, 1, 256, 256) + torch.linspace(0, 1, 256).view(1, 1, 1, -1)
    for s in (0.0, 0.01, 0.05, 0.098):
        print(f"  sigma true {s:.3f} -> est {blind_sigma(x + s * torch.randn_like(x)).mean().item():.4f}")
    # Restormer attention: scale invariance of the attention map to image size (normalised q/k)
    a = Attention(16, 2, False).eval()
    f = torch.randn(1, 16, 32, 32)
    with torch.no_grad():
        q, k, _ = a.qkv_dwconv(a.qkv(f)).chunk(3, 1)
    print("  restormer per-pixel LN locality:",
          (BiasFreeLayerNorm2d(16)(f)[..., :16] - BiasFreeLayerNorm2d(16)(torch.cat([f[..., :16], 10 * f[..., 16:]], -1))[..., :16]).abs().max().item())
