import hashlib
import json
import math
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from backend import prepare

CUDA_BINARY = prepare()
from gsplat import rasterization
from gsplat.cuda._wrapper import (fully_fused_projection, isect_offset_encode,
                                 isect_tiles, rasterize_to_pixels, spherical_harmonics)


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    for attempt in range(21):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 20:
                raise
            time.sleep(.05)


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def gpu_memory():
    p = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.total,memory.used,memory.free',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return dict(zip(['total_mib', 'used_mib', 'free_mib'], map(float, p.stdout.strip().split(','))))


class MemoryMonitor:
    def __init__(self):
        self.initial = gpu_memory()
        self.peak = self.initial['used_mib']
        self.error = None
        self.stop = threading.Event()
        threading.Thread(target=self.poll, daemon=True).start()

    def poll(self):
        while not self.stop.wait(1):
            try:
                self.peak = max(self.peak, gpu_memory()['used_mib'])
            except Exception as error:
                self.error = str(error)

    def stats(self):
        return {'initial': self.initial, 'device_peak_used_mib': self.peak,
                'torch_peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                'torch_peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                'poll_error': self.error}


def render_reference(gaussians, scene, index):
    image, alpha, meta = rasterization(
        **gaussians, viewmats=scene.w2c[index:index+1], Ks=scene.ks[index:index+1],
        width=scene.width, height=scene.height, sh_degree=1, packed=False,
        near_plane=.01, far_plane=1e10, render_mode='RGB+ED', rasterize_mode='classic')
    return image, alpha


def raster_block(means2d, conics, colors, opacities, radii, depths, x, y, width, height):
    if width <= 128 and height <= 128:
        torch.cuda.empty_cache()
    shifted = means2d - means2d.new_tensor([x, y])
    with torch.no_grad():
        mask = ((radii > 0).all(-1) & (shifted[..., 0]+radii[..., 0] > 0)
                & (shifted[..., 1]+radii[..., 1] > 0)
                & (shifted[..., 0]-radii[..., 0] < width)
                & (shifted[..., 1]-radii[..., 1] < height))[0]
    m, r, d = shifted[:, mask], radii[:, mask], depths[:, mask]
    c, o, rgbd = conics[:, mask], opacities[:, mask], colors[:, mask]
    tw, th = math.ceil(width/16), math.ceil(height/16)
    _, intersections, ids = isect_tiles(m, r, d, 16, tw, th, packed=False, n_images=1)
    offsets = isect_offset_encode(intersections, 1, tw, th)
    return rasterize_to_pixels(m, c, rgbd, o, width, height, 16, offsets, ids, packed=False)


def render(gaussians, scene, index, block_size=None):
    """Full-camera projection; split only compositing workspace when memory requires.

    All pixels are reassembled before the full-resolution losses. Projection uses
    the original full camera, so this does not change its FOV/clamping or train patches.
    """
    view, k = scene.w2c[index:index+1], scene.ks[index:index+1]
    radii, means2d, depths, conics, _ = fully_fused_projection(
        gaussians['means'], None, gaussians['quats'], gaussians['scales'], view, k,
        scene.width, scene.height, eps2d=.3, packed=False, near_plane=.01, far_plane=1e10,
        opacities=gaussians['opacities'])
    dirs = gaussians['means'][None] - torch.linalg.inv(view)[:, None, :3, 3]
    colors = spherical_harmonics(1, dirs, gaussians['colors'][None], masks=(radii>0).all(-1))
    colors = torch.cat([(colors+.5).clamp_min(0), depths[..., None]], -1)
    opacity = gaussians['opacities'][None]
    if block_size is None:
        with torch.no_grad():
            limit = means2d.new_tensor([math.ceil(scene.width/16), math.ceil(scene.height/16)])
            lower = torch.minimum(((means2d-radii)/16).floor().clamp_min(0), limit)
            upper = torch.minimum(((means2d+radii)/16).ceil().clamp_min(0), limit)
            pairs = ((upper-lower).prod(-1) * (radii>0).all(-1)).sum().item()
            free, total = torch.cuda.mem_get_info()
            block_size = 128 if pairs*48 > free*.3 else max(scene.width, scene.height)
            if hasattr(scene, 'render_debug_path'):
                write_json(scene.render_debug_path, {'frame': scene.names[index], 'scene': scene.name,
                           'estimated_tile_pairs': pairs, 'block_size': block_size,
                           'cuda_free_mib': free/2**20, 'allocated_mib': torch.cuda.memory_allocated()/2**20,
                           'reserved_mib': torch.cuda.memory_reserved()/2**20})
    rows, alpha_rows = [], []
    for y in range(0, scene.height, block_size):
        parts, alphas = [], []
        for x in range(0, scene.width, block_size):
            args = (means2d, conics, colors, opacity, radii, depths, x, y,
                    min(block_size, scene.width-x), min(block_size, scene.height-y))
            if torch.is_grad_enabled() and means2d.requires_grad:
                rgbd, alpha = checkpoint(raster_block, *args, use_reentrant=False)
            else:
                rgbd, alpha = raster_block(*args)
            parts.append(rgbd)
            alphas.append(alpha)
            if block_size <= 128:
                torch.cuda.empty_cache()
        rows.append(torch.cat(parts, 2))
        alpha_rows.append(torch.cat(alphas, 2))
    image, alpha = torch.cat(rows, 1), torch.cat(alpha_rows, 1)
    image = torch.cat([image[..., :3], image[..., 3:]/alpha.clamp_min(1e-10)], -1)
    return image, alpha


def ssim(x, y):
    x, y = x.permute(0, 3, 1, 2), y.permute(0, 3, 1, 2)
    kernel = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = (-kernel.square() / (2 * 1.5**2)).exp()
    kernel = kernel / kernel.sum()
    values = torch.cat([x, y, x*x, y*y, x*y], 1)
    values = F.conv2d(values, kernel.view(1, 1, 1, 11).expand(15, 1, 1, 11), groups=15)
    values = F.conv2d(values, kernel.view(1, 1, 11, 1).expand(15, 1, 11, 1), groups=15)
    mx, my, xx, yy, xy = values.chunk(5, 1)
    return (((2*mx*my+.01**2) * (2*(xy-mx*my)+.03**2)) /
            ((mx.square()+my.square()+.01**2) * (xx-mx.square()+yy-my.square()+.03**2))).mean()


def psnr(x, y):
    return float(-10 * torch.log10((x-y).square().mean().clamp_min(1e-12)))


def save_rgb(path, image):
    value = image.detach().clamp(0, 1).cpu().numpy()
    if value.ndim == 4:
        value = value[0]
    Image.fromarray((value * 255).round().astype(np.uint8)).save(path)
