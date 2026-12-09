"""렌더 손실 L1 + SSIM + LPIPS. 전부 autocast 끄고 float32 (bf16 SSIM 은 학습을 붕괴시킨다)."""
import torch
import torch.nn.functional as F

_win = {}


def ssim(x, y):  # [1,3,H,W] float32
    if x.device not in _win:
        g = torch.exp(-((torch.arange(11, device=x.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        _win[x.device] = (g[:, None] * g[None]).expand(3, 1, 11, 11).contiguous()
    w = _win[x.device]
    mu_x, mu_y = F.conv2d(x, w, groups=3), F.conv2d(y, w, groups=3)
    sxx = F.conv2d(x * x, w, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, groups=3) - mu_x * mu_y
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))).mean()


def make_lpips(net, dev):
    import lpips

    lp = lpips.LPIPS(net=net, verbose=False).to(dev).eval()
    for p in lp.parameters():
        p.requires_grad_(False)
    return lp


@torch.autocast("cuda", enabled=False)
def render_loss(r, y, lp, c):
    """r, y [3,H,W] in [0,1]. 이미지 전체에 건다(마스크 없음)."""
    r, y = r.float()[None], y.float()[None]
    return c.w_l1 * (r - y).abs().mean() + c.w_ssim * (1 - ssim(r, y)) + c.w_lpips * lp(r * 2 - 1, y * 2 - 1).mean()


def psnr(r, y):
    return (-10 * torch.log10(((r.float().clamp(0, 1) - y.float()) ** 2).mean())).item()
