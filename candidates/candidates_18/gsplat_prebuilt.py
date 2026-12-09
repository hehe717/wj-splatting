"""gsplat 3DGS 래스터 바인딩. 원격(Linux)은 pip gsplat, 이 Windows PC 는 빌드된 fork(pip gsplat 1.5.3 JIT 는 깨짐)."""
import importlib.machinery
import importlib.util
import os
import sys
import types

import torch


def _setup_gsplat():
    if os.name != "nt" or "gsplat" in sys.modules:
        return
    fork = os.environ.get("GSPLAT_FORK_DIR", "C:/Users/nawon/ws/lgtm/extern/gsplat")
    pyd = os.environ.get(
        "GSPLAT_PYD",
        os.path.expandvars("%LOCALAPPDATA%/torch_extensions/torch_extensions/Cache/py313_cu128/gsplat_cuda/gsplat_cuda.pyd"),
    )
    if not (os.path.isdir(fork) and os.path.isfile(pyd)):
        return
    sys.path.insert(0, fork)
    loader = importlib.machinery.ExtensionFileLoader("gsplat_cuda", pyd)
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("gsplat_cuda", loader))
    loader.exec_module(mod)
    backend = types.ModuleType("gsplat.cuda._backend")
    backend._C = mod
    sys.modules["gsplat.cuda._backend"] = backend


_setup_gsplat()
from gsplat import rasterization  # noqa: E402


@torch.autocast("cuda", enabled=False)
def render(g, V, K, W, H, sh_degree):
    """g: Decoder 출력(입력 카메라계, m). V [4,4] 입력 카메라 → 타깃 카메라, K [3,3] (cx = W/2 관례). 반환 [3,H,W], 배경 검정."""
    img, _, _ = rasterization(g["means"].float(), g["quats"].float(), g["scales"].float(), g["opacities"].float(),
                              g["sh"].float(), V[None].float(), K[None].float(), W, H,
                              near_plane=0.01, far_plane=1000.0, sh_degree=sh_degree)
    return img[0].permute(2, 0, 1)
