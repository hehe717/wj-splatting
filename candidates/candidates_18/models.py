"""reports/structure-png-revision.html 의 모델. AE = 1단계 Encoder/Decoder(⑧⑨), FM = 그림 B(①~⑦, ⑩)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from data import local_scale, uncontract

DINOV3 = {
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3_vith16plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
}
PATCH = 16


def pe(x, nf):
    """γ(x) = [x, sin(2^k πx), cos(2^k πx)]_{k<nf}. [...,3] → [...,3(2nf+1)]"""
    xf = x[..., None] * ((2.0 ** torch.arange(nf, device=x.device)) * math.pi)
    return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


def mlp(i, d):
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))


class Attn(nn.Module):
    """pre-LN 어텐션. ctx 가 없으면 self. 마스크 없음."""

    def __init__(s, d, h, cross=False):
        super().__init__()
        s.h, s.n = h, nn.LayerNorm(d)
        s.nk = nn.LayerNorm(d) if cross else None
        s.q, s.kv, s.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(s, x, ctx=None):
        B, L, d = x.shape
        xn = s.n(x)
        c = xn if ctx is None else s.nk(ctx)
        q = s.q(xn).view(B, L, s.h, -1).transpose(1, 2)
        k, v = s.kv(c).view(B, c.shape[1], 2, s.h, -1).permute(2, 0, 3, 1, 4)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            o = F.scaled_dot_product_attention(q, k, v)
        return x + s.o(o.transpose(1, 2).reshape(B, L, d))


class Block(nn.Module):
    """(cross Attn) → (S·A) → FFN."""

    def __init__(s, d, h, cross, self_attn):
        super().__init__()
        s.ca = Attn(d, h, True) if cross else None
        s.sa = Attn(d, h) if self_attn else None
        s.n = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, ctx=None):
        if s.ca is not None:
            x = s.ca(x, ctx)
        if s.sa is not None:
            x = s.sa(x)
        return x + s.ff(s.n(x))


class AE(nn.Module):
    """latent 토큰 z = [p | f]. p = 압축한 입력 카메라 좌표(data.contract), f = Encoder 출력(affine 없는 LayerNorm)."""

    def __init__(s, c):
        super().__init__()
        s.c = c
        g = 3 * (2 * c.pe_freqs + 1)
        s.n_sh = (c.sh_degree + 1) ** 2
        s.n_par = 11 + 3 * s.n_sh  # offset3 scale3 rot4 opacity1 SH
        # Encoder: Q = PE(p), K/V = 앵커 셀의 조밀 점(상대 위치 + 색)
        s.qa = mlp(g, c.enc_width)
        s.pt = mlp(3 * 13 + 3, c.enc_width)
        s.enc = nn.ModuleList([Block(c.enc_width, c.enc_heads, True, False) for _ in range(c.enc_depth)])
        s.tof = nn.Sequential(nn.LayerNorm(c.enc_width), nn.Linear(c.enc_width, c.df), nn.LayerNorm(c.df, elementwise_affine=False))
        # Decoder: Self-Attn → 앵커당 N_G 개
        s.fin = nn.Linear(c.df, c.dec_width)
        s.pa = mlp(g, c.dec_width)
        s.dec = nn.ModuleList([Block(c.dec_width, c.dec_heads, False, True) for _ in range(c.dec_depth)])
        s.head = nn.Sequential(nn.LayerNorm(c.dec_width), nn.Linear(c.dec_width, c.ng * s.n_par))
        nn.init.normal_(s.head[1].weight, std=1e-3); nn.init.zeros_(s.head[1].bias)
        s.register_buffer("slot", torch.randn(c.ng, 3) * 0.7)  # 슬롯별 초기 offset 방향(대칭 깨기)

    def encode(s, p, rel, col):
        """p [N,3] latent 좌표, rel [N,kv,3], col [N,kv,3] → f [N,D_f]"""
        q = s.qa(pe(p, s.c.pe_freqs))[:, None]
        ctx = s.pt(torch.cat([pe(rel, 6), col], -1))
        for b in s.enc:
            q = b(q, ctx)
        return s.tof(q[:, 0])

    def decode(s, z):
        """z [N',3+D_f] → 가우시안 N'·N_G 개 (입력 카메라 좌표, m). 중심 = p_i + offset, R_a 는 들어온 p 에서 다시 잰다."""
        c = s.c
        p, f = z[:, :3], z[:, 3:]
        x = (s.fin(f) + s.pa(pe(p, c.pe_freqs)))[None]
        for b in s.dec:
            x = b(x)
        o = s.head(x[0]).float().view(-1, c.ng, s.n_par)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            A = uncontract(p, c)
            R = local_scale(A, c.ra_knn)[:, None, None]
        return dict(
            means=(A[:, None] + torch.tanh(o[..., :3] + s.slot) * c.offset_max_ra * R).reshape(-1, 3),
            scales=(R * torch.exp((o[..., 3:6] + c.scale_bias).clamp(max=c.scale_log_max))).reshape(-1, 3),
            quats=F.normalize(o[..., 6:10] + torch.tensor([1.0, 0, 0, 0], device=o.device), dim=-1).reshape(-1, 4),
            opacities=torch.sigmoid(o[..., 10] + c.opacity_bias).reshape(-1),
            sh=o[..., 11:].reshape(-1, s.n_sh, 3),  # gsplat: 색 = SH(방향) + 0.5
        )


class ImageTokens(nn.Module):
    """①②⑩: 2K 한 스케일. DINOv3 ❄ 4층 tap → 층마다 LayerNorm → [T,4C] → Linear → [T,D], + 패치 중심 광선 방향 PE(d)."""

    def __init__(s, c):
        super().__init__()
        from transformers import AutoModel

        s.c = c
        s.bb = AutoModel.from_pretrained(DINOV3[c.backbone], dtype=torch.float32).eval().requires_grad_(False)
        L, C = s.bb.config.num_hidden_layers, s.bb.config.hidden_size
        s.taps = [round(1 + k * (L - 1) / 3) for k in range(4)]  # 블록 번호(1부터). hidden_states[b] = 블록 b 출력
        s.n_prefix = 1 + s.bb.config.num_register_tokens
        s.norms = nn.ModuleList([nn.LayerNorm(C) for _ in s.taps])
        s.proj = nn.Linear(4 * C, c.D)
        s.ray = nn.Linear(3 * (2 * c.pe_freqs + 1), c.D)
        s.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        s.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(s, mode=True):
        super().train(mode)
        s.bb.eval()
        return s

    def forward(s, img, K):
        """img [B,3,H,W] in [0,1], K [B,3,3] → [B,T,D]"""
        B, _, H, W = img.shape
        with torch.no_grad():
            hs = s.bb(pixel_values=(img - s.mean) / s.std, output_hidden_states=True).hidden_states
        x = s.proj(torch.cat([n(hs[b][:, s.n_prefix:]) for n, b in zip(s.norms, s.taps)], -1))
        v, u = torch.meshgrid(torch.arange(H // PATCH, device=img.device) * PATCH + PATCH / 2,
                              torch.arange(W // PATCH, device=img.device) * PATCH + PATCH / 2, indexing="ij")
        uv1 = torch.stack([u, v, torch.ones_like(u)], -1).reshape(1, -1, 3)  # 패치 중심 픽셀 (행 우선, DINO 토큰 순서)
        d = F.normalize(uv1 @ torch.linalg.inv(K.float()).transpose(1, 2), dim=-1)  # d = normalize(K⁻¹[u,v,1])
        return x + s.ray(pe(d, s.c.pe_freqs))


class FM(nn.Module):
    """그림 B: h₀ = W·f + PE(p) + emb(t) → [Attn(K,V = 이미지 토큰) → S·A → FFN] × depth → velocity [N,3+D_f]."""

    def __init__(s, c):
        super().__init__()
        s.c = c
        s.img = ImageTokens(c)
        s.W = nn.Linear(c.df, c.D)
        s.pe = nn.Linear(3 * (2 * c.pe_freqs + 1), c.D)
        s.temb = nn.Sequential(nn.Linear(c.dt, c.D), nn.SiLU(), nn.Linear(c.D, c.D))
        s.blocks = nn.ModuleList([Block(c.D, c.fm_heads, True, True) for _ in range(c.fm_depth)])
        s.out = nn.Sequential(nn.LayerNorm(c.D), nn.Linear(c.D, 3 + c.df))
        nn.init.zeros_(s.out[1].weight); nn.init.zeros_(s.out[1].bias)

    def forward(s, z, t, ctx):
        """z [B,N,3+D_f], t [B], ctx [B,T,D] → v [B,N,3+D_f] (float32)"""
        half = s.c.dt // 2
        a = t[:, None] * 1000 * torch.exp(-math.log(10000) * torch.arange(half, device=z.device) / half)
        h = s.W(z[..., 3:]) + s.pe(pe(z[..., :3], s.c.pe_freqs)) + s.temb(torch.cat([a.sin(), a.cos()], -1))[:, None]
        for b in s.blocks:
            h = b(h, ctx)
        return s.out(h).float()

    @torch.no_grad()
    def sample(s, ctx, N, S, gen):
        """x₀ ~ 𝒩(0,I) 에서 z ← z + v/S 를 S 번 (t: 0 → 1)."""
        B = ctx.shape[0]
        z = torch.randn(B, N, 3 + s.c.df, device=ctx.device, generator=gen)
        for k in range(S):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = z + s(z, torch.full((B,), k / S, device=ctx.device), ctx) / S
        return z
