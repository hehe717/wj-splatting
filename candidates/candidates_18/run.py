"""reports/structure-png-revision.html 구현의 진입점.

1단계  python run.py ae    --out <dir> [--preset local|remote] [--설정 값 ...]
2단계  python run.py fm    --out <dir> --ae_ckpt <dir>/ae.pt [--설정 값 ...]        (Encoder·Decoder 고정)
추론   python run.py infer --out <dir> --ckpt <dir>/fm.pt --scene street_001 --view 0000   (GT test 뷰와 PSNR 비교)
       python run.py infer --out <dir> --ckpt <dir>/fm.pt --image a.png --fl 1365.33       (사진 1장, 입력 뷰만 렌더)
설정 이름과 기본값은 config.py.
"""
import argparse
import dataclasses
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PRESETS, Config  # noqa: E402
from data import Scene, contract  # noqa: E402
from gsplat_prebuilt import render  # noqa: E402
from losses import make_lpips, psnr, render_loss  # noqa: E402
from models import AE, FM  # noqa: E402

dev = "cuda"


def log(*s):
    print(*s, flush=True)


def lr_at(step, steps, c):
    return min(1, (step + 1) / c.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))


def load_samples(c):
    """[(씬, 입력 뷰 index)]"""
    out = []
    for name in c.scenes.split(","):
        sc = Scene(c.data_root, name)
        v = sc.train
        if c.max_input_views:
            v = [v[i] for i in np.linspace(0, len(v) - 1, c.max_input_views).round().astype(int)]
        out += [(sc, i) for i in v]
    return out


def latent(ae, sc, i, c):
    """깨끗한 x₁ = [p | f] [N,3+D_f]"""
    A, rel, col = sc.sample(i, c, dev)
    p = contract(A, c)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([p, ae.encode(p, rel, col).float()], -1)


def perturb(z, c):
    """2-1절: p 흔들기, f 잡음, 앵커 드롭(집합에서 실제로 뺌)."""
    on = torch.rand(3) < c.perturb_prob
    amt = torch.rand(3)
    p, f = z[:, :3], z[:, 3:]
    if on[0]:
        p = p + amt[0] * c.sigma_p_max * torch.randn_like(p)
    if on[1]:
        f = f + amt[1] * c.sigma_f_max * torch.randn_like(f)
    z = torch.cat([p, f], -1)
    if on[2]:
        z = z[torch.randperm(len(z), device=z.device)[int(amt[2] * c.rho_max * len(z)):]]
    return z


def save_png(path, r):
    cv2.imwrite(path, (r.clamp(0, 1).permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8))


def finish(out, name, res):
    res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
    json.dump(res, open(f"{out}/{name}", "w"), indent=1)
    log(name, res)


def train_ae(c, out):
    samples = load_samples(c)
    ae = AE(c).to(dev)
    lp = make_lpips(c.lpips_net, dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=c.ae_lr, weight_decay=0.0)
    log(f"AE params {sum(p.numel() for p in ae.parameters()) / 1e6:.2f} M; samples {len(samples)}; gaussians {c.N * c.ng}")
    rng = np.random.default_rng(c.seed)
    t0, lsum = time.time(), 0.0
    for step in range(c.ae_steps):
        for g in opt.param_groups:
            g["lr"] = c.ae_lr * lr_at(step, c.ae_steps, c)
        sc, i = samples[rng.integers(len(samples))]
        z = perturb(latent(ae, sc, i, c), c)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gs = ae.decode(z)
        loss = 0.0
        for j in rng.choice(sc.train, c.views_per_step, replace=False):
            loss = loss + render_loss(render(gs, sc.rel(i, j).to(dev), sc.K.to(dev), sc.W, sc.H, c.sh_degree), sc.image_f(j, dev), lp, c)
        loss = loss / c.views_per_step
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
        opt.step()
        lsum += loss.item()
        if (step + 1) % c.log_every == 0:
            log(f"step {step + 1} loss {lsum / c.log_every:.4f} {(time.time() - t0) / 60:.1f} min peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
            lsum = 0.0
        if (step + 1) % c.save_every == 0 or step + 1 == c.ae_steps:
            torch.save({"cfg": dataclasses.asdict(c), "ae": ae.state_dict()}, f"{out}/ae.pt")
    # 깨끗한 x₁ 을 풀어 test 뷰 PSNR (첫 샘플)
    sc, i = samples[0]
    ae.eval()
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gs = ae.decode(latent(ae, sc, i, c))
        ps = []
        for j in sc.test[:3]:
            r = render(gs, sc.rel(i, j).to(dev), sc.K.to(dev), sc.W, sc.H, c.sh_degree)
            ps.append(psnr(r, sc.image_f(j, dev)))
        save_png(f"{out}/ae_{sc.name}_{sc.names[j]}.png", r)
    finish(out, "ae_metrics.json", dict(steps=c.ae_steps, minutes=(time.time() - t0) / 60, test_psnr=ps))


def train_fm(c, out, ae_state):
    samples = load_samples(c)
    ae = AE(c).to(dev).eval().requires_grad_(False)
    ae.load_state_dict(ae_state)
    fm = FM(c).to(dev)
    params = [p for p in fm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=c.fm_lr, weight_decay=0.0)
    log(f"FM trainable params {sum(p.numel() for p in params) / 1e6:.2f} M; taps {fm.img.taps}; samples {len(samples)}")
    w = torch.cat([torch.full((3,), c.fm_w_p), torch.full((c.df,), c.fm_w_f)]).to(dev)
    rng = np.random.default_rng(c.seed)
    t0, lsum = time.time(), 0.0
    for step in range(c.fm_steps):
        for g in opt.param_groups:
            g["lr"] = c.fm_lr * lr_at(step, c.fm_steps, c)
        batch = [samples[k] for k in rng.integers(len(samples), size=c.batch_size)]
        with torch.no_grad():
            x1 = torch.stack([latent(ae, sc, i, c) for sc, i in batch])  # 섭동 없는 Encoder(GT)
        img = torch.stack([sc.image_f(i, dev) for sc, i in batch])
        K = torch.stack([sc.K for sc, _ in batch]).to(dev)
        x0 = torch.randn_like(x1)  # 토큰 i 의 x₀ 는 x₁ 의 토큰 i 와 독립(무작위 짝)
        t = torch.rand(len(batch), device=dev)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = fm(xt, t, fm.img(img, K))
        loss = (w * (v - (x1 - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        lsum += loss.item()
        if step == 0:
            log(f"x1 std: p {x1[..., :3].std().item():.3f} f {x1[..., 3:].std().item():.3f}")
        if (step + 1) % c.log_every == 0:
            log(f"step {step + 1} loss {lsum / c.log_every:.4f} {(time.time() - t0) / 60:.1f} min peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
            lsum = 0.0
        if (step + 1) % c.save_every == 0 or step + 1 == c.fm_steps:
            sd = {k: v for k, v in fm.state_dict().items() if not k.startswith("img.bb.")}  # DINOv3 ❄ 는 저장 안 함
            torch.save({"cfg": dataclasses.asdict(c), "ae": ae_state, "fm": sd}, f"{out}/fm.pt")
    finish(out, "fm_metrics.json", dict(steps=c.fm_steps, minutes=(time.time() - t0) / 60))


@torch.no_grad()
def infer(c, out, ck, a):
    ae = AE(c).to(dev).eval()
    ae.load_state_dict(ck["ae"])
    fm = FM(c).to(dev).eval()
    fm.load_state_dict(ck["fm"], strict=False)
    eye = torch.eye(4, device=dev)
    if a.scene:
        sc = Scene(c.data_root, a.scene)
        i = sc.names.index(a.view)
        img, K, W, H = sc.image_f(i, dev), sc.K.to(dev), sc.W, sc.H
        views = [("input", eye, img)] + [(sc.names[j], sc.rel(i, j).to(dev), sc.image_f(j, dev)) for j in sc.test]
    else:
        img = torch.from_numpy(cv2.imread(a.image)[:, :, ::-1].copy()).to(dev).permute(2, 0, 1).float() / 255
        H, W = img.shape[1:]
        K = torch.tensor([[a.fl, 0, W / 2], [0, a.fl, H / 2], [0, 0, 1]], device=dev)
        views = [("input", eye, None)]
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = fm.img(img[None], K[None])
    z1 = fm.sample(ctx, c.N, c.S, torch.Generator(device=dev).manual_seed(c.seed))[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gs = ae.decode(z1)
    sec = time.time() - t0
    torch.save({k: v.cpu() for k, v in gs.items()}, f"{out}/gaussians.pt")
    res = dict(seconds=sec, gaussians=len(gs["means"]), psnr={})
    for name, V, y in views:
        r = render(gs, V, K, W, H, c.sh_degree)
        save_png(f"{out}/render_{name}.png", r)
        if y is not None:
            res["psnr"][name] = psnr(r, y)
    finish(out, "infer_metrics.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ae", "fm", "infer"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="local")
    ap.add_argument("--ae_ckpt")
    ap.add_argument("--ckpt")
    ap.add_argument("--scene")
    ap.add_argument("--view", default="0000")
    ap.add_argument("--image")
    ap.add_argument("--fl", type=float, help="초점거리(px), --image 와 함께")
    for f in dataclasses.fields(Config):
        ap.add_argument(f"--{f.name}", type=type(f.default))
    a = ap.parse_args()
    over = {f.name: getattr(a, f.name) for f in dataclasses.fields(Config) if getattr(a, f.name) is not None}
    ck = torch.load(a.ae_ckpt if a.cmd == "fm" else a.ckpt) if a.cmd != "ae" else None
    c = Config(**{**(ck["cfg"] if ck else PRESETS[a.preset]), **over})  # ae: preset + CLI / fm·infer: ckpt 설정 + CLI
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(c.seed)
    if a.cmd == "ae":
        train_ae(c, a.out)
    elif a.cmd == "fm":
        train_fm(c, a.out, ck["ae"])
    else:
        infer(c, a.out, ck, a)
