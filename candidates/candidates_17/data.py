"""Daz 2K 씬 로더 + 1단계 입력 만들기 (조밀 색 점구름 → 앵커 ⑪ → Encoder K/V 이웃). 결과는 cache_dir 에 저장한다.

좌표: 한 샘플 = (씬, 입력 뷰). 모든 3D 는 입력 뷰의 OpenCV 카메라 좌표(m). 조밀 점구름은 씬의 train 뷰 전체에서 만들므로
입력 화면 밖·카메라 뒤(z<=0)의 표면도 포함한다.
"""
import functools
import json
import os

import cv2
import numpy as np
import OpenEXR
import torch

_FLIP = np.diag([1, -1, -1, 1.0])  # OpenGL → OpenCV


def contract(x, c):
    """m 좌표 → latent p (반지름 2/p_std 공 안)."""
    u = x / c.contract_scale_m
    r = u.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.where(r > 1, (2 - 1 / r) * u / r, u) / c.p_std


def uncontract(p, c):
    """latent p → m 좌표."""
    y = p.float() * c.p_std
    r = y.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.where(r > 1, y / r / (2 - r.clamp(max=c.contract_max_norm)), y) * c.contract_scale_m


def nearest(Q, X, k, chunk):
    out_d, out_i = [], []
    for s in range(0, len(Q), chunk):
        dd, ii = torch.cdist(Q[s:s + chunk], X).topk(k, dim=1, largest=False)
        out_d.append(dd); out_i.append(ii)
    return torch.cat(out_d), torch.cat(out_i)


def local_scale(A, k):
    """R_a [N]: 최근접 앵커 k 개까지의 평균 거리(m)."""
    d, _ = nearest(A, A, k + 1, 2048)
    return d[:, 1:].mean(1).clamp(min=1e-3)


def fps(X, n, scale, seed):
    """a_k = argmax_j min_l ‖x_j − a_l‖ / scale_j. scale=None 이면 3D 균일 FPS."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    idx = torch.empty(n, dtype=torch.long, device=X.device)
    idx[0] = torch.randint(len(X), (1,), device=X.device, generator=g)
    d = torch.full((len(X),), float("inf"), device=X.device)
    w = None if scale is None else 1.0 / scale
    for k in range(1, n):
        dk = (X - X[idx[k - 1]]).norm(dim=1)
        d = torch.minimum(d, dk if w is None else dk * w)
        idx[k] = d.argmax()
    return idx


class Scene:
    def __init__(s, root, name):
        s.dir, s.name = f"{root}/{name}", name
        meta = json.load(open(f"{s.dir}/transforms.json"))
        test = set(n[:-4] for n in json.load(open(f"{s.dir}/splits.json"))["test"])
        s.W, s.H = meta["w"], meta["h"]
        # cx = W/2 관례(픽셀 중심 = 정수 + 0.5). gsplat 과 같다.
        s.K = torch.tensor([[meta["fl_x"], 0, meta["cx"]], [0, meta["fl_y"], meta["cy"]], [0, 0, 1]], dtype=torch.float32)
        s.names = [os.path.basename(fr["file_path"])[:-4] for fr in meta["frames"]]
        s.c2w = np.stack([np.array(fr["transform_matrix"]) @ _FLIP for fr in meta["frames"]])
        s.train = [i for i, n in enumerate(s.names) if n not in test]
        s.test = [i for i, n in enumerate(s.names) if n in test]

    @functools.lru_cache(maxsize=32)
    def image(s, i):
        """uint8 [H,W,3] RGB (CPU)."""
        return torch.from_numpy(cv2.imread(f"{s.dir}/images/{s.names[i]}.png")[:, :, ::-1].copy())

    def image_f(s, i, dev):
        return s.image(i).to(dev).permute(2, 0, 1).float() / 255

    def depth(s, i):
        with OpenEXR.File(f"{s.dir}/depth/{s.names[i]}.exr") as f:
            return torch.from_numpy(f.channels()["V"].pixels.copy())

    def rel(s, i, j):
        """입력 뷰 i 카메라 좌표 → 뷰 j 카메라 좌표 [4,4]."""
        return torch.tensor(np.linalg.inv(s.c2w[j]) @ s.c2w[i], dtype=torch.float32)

    @functools.lru_cache(maxsize=1)
    def dense(s, c, dev):
        """조밀 색 점구름 (world, m): P [M,3], C [M,3] in [0,1]. train 뷰 RGB+depth 역투영 → voxel 평균."""
        f = f"{c.cache_dir}/{s.name}/dense_s{c.backproj_stride}_v{c.voxel_m}.pt"
        if os.path.isfile(f):
            d = torch.load(f)
            return d["P"].to(dev), d["C"].to(dev).float() / 255
        st = c.backproj_stride
        u = (torch.arange(0, s.W, st, device=dev) + 0.5 - s.K[0, 2]) / s.K[0, 0]
        v = (torch.arange(0, s.H, st, device=dev) + 0.5 - s.K[1, 2]) / s.K[1, 1]
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        ray = torch.stack([uu, vv, torch.ones_like(uu)], -1)
        P, C = [], []
        for i in s.train:
            z = s.depth(i).to(dev)[::st, ::st]
            R = torch.tensor(s.c2w[i], dtype=torch.float32, device=dev)
            ok = z > 0  # 깊이 무효값 0 (데이터 유효성)
            P.append((ray * z[..., None])[ok] @ R[:3, :3].T + R[:3, 3])
            C.append(s.image(i).to(dev)[::st, ::st][ok].float())
        P, C = torch.cat(P), torch.cat(C)
        k = torch.floor(P / c.voxel_m).long() + 2 ** 20
        _, inv = torch.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_inverse=True)
        n = int(inv.max()) + 1
        cnt = torch.zeros(n, device=dev).index_add_(0, inv, torch.ones(len(inv), device=dev))[:, None]
        P = torch.zeros(n, 3, device=dev).index_add_(0, inv, P) / cnt
        C = torch.zeros(n, 3, device=dev).index_add_(0, inv, C) / cnt
        os.makedirs(os.path.dirname(f), exist_ok=True)
        torch.save({"P": P.cpu(), "C": C.round().byte().cpu()}, f)
        return P, C / 255

    @functools.lru_cache(maxsize=64)
    def sample(s, i, c, dev):
        """입력 뷰 i 의 1단계 입력: A [N,3] 앵커(m), rel [N,kv,3] 셀 점의 (x − a)/R_a, col [N,kv,3]."""
        f = (f"{c.cache_dir}/{s.name}/smp_{s.names[i]}_N{c.N}_{c.placement}_d{c.placement_dmin_m}_kv{c.kv}_k{c.ra_knn}"
             f"_s{c.backproj_stride}_v{c.voxel_m}_seed{c.seed}.pt")
        if not os.path.isfile(f):
            P, C = s.dense(c, dev)
            T = torch.tensor(np.linalg.inv(s.c2w[i]), dtype=torch.float32, device=dev)
            P = P @ T[:3, :3].T + T[:3, 3]
            scale = P.norm(dim=1).clamp(min=c.placement_dmin_m) if c.placement == "screen" else None
            A = P[fps(P, c.N, scale, c.seed)]
            Ra = local_scale(A, c.ra_knn)
            cell = nearest(P, A, 1, 4096)[1][:, 0]  # 조밀 점 → 최근접 앵커
            order = torch.argsort(cell)
            cnt = torch.bincount(cell, minlength=c.N)
            start = torch.cumsum(cnt, 0) - cnt
            g = torch.Generator(device=dev).manual_seed(c.seed + 1)
            nb = order[start[:, None] + (torch.rand(c.N, c.kv, device=dev, generator=g) * cnt[:, None]).long().clamp(max=cnt[:, None] - 1)]
            torch.save({"A": A.cpu(), "rel": ((P[nb] - A[:, None]) / Ra[:, None, None]).half().cpu(),
                        "col": (C[nb] * 255).round().byte().cpu()}, f)
        d = torch.load(f)
        return d["A"].to(dev), d["rel"].to(dev).float(), d["col"].to(dev).float() / 255
