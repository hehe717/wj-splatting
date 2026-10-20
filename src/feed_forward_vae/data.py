"""Synthetic structured scenes and full DAZ SH1 teachers; no decoder side channels."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from model import encode_features
from runtime import render, sha256

DATA = Path('C:/Users/nawon/ws/data/daz/daz_static_2k')
TEACHERS = Path('experiments/daz_gs_gt/20261016_mcmc_1m_2k/production')


def quaternion_multiply(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat([aw*bw-(av*bv).sum(-1, keepdim=True), aw*bv+bw*av+torch.cross(av.expand_as(bv), bv, dim=-1)], -1)


class Scene:
    def finish(self, size, bounds=None, grid_power=1):
        if bounds is None:
            lo, hi = self.gaussians['means'].amin(0), self.gaussians['means'].amax(0)
            side = (hi-lo).max() * 1.02 + .002
            self.extent = side.expand(3).clone()
            self.origin = (lo+hi-self.extent) / 2
        else:
            self.origin, self.extent = bounds
        self.basic, self.ids, self.alpha, self.target_p = encode_features(
            self.gaussians, self.origin, self.extent, size, grid_power=grid_power)
        self.total = len(self.basic)
        self.manifest.update({'origin': self.origin.tolist(), 'extent': self.extent.tolist(),
                              'aabb_policy': 'teacher-derived fixed bounds, codec reconstruction only',
                              'gaussians': self.total, 'resolution': [self.width, self.height],
                              'active_cells': int((torch.bincount(self.ids, minlength=size**3)>0).sum())})
        if grid_power != 1:
            self.manifest['grid_power'] = grid_power

    def image(self, index):
        if self.image_paths is None:
            return render(self.gaussians, self, index)[0][..., :3].clamp(0, 1)
        with Image.open(self.image_paths[index]) as image:
            array = np.array(image.convert('RGB'), copy=True)
        return torch.from_numpy(array).cuda().float()[None] / 255


def load_daz(name, size=16, data=DATA, teachers=TEACHERS, prepared_bounds=None, grid_power=1):
    scene = Scene()
    scene.name = name
    root, teacher = data / name, teachers / name
    metadata = json.loads((root/'transforms.json').read_text(encoding='utf-8'))
    splits = json.loads((root/'splits.json').read_text(encoding='utf-8'))
    verification = json.loads((teacher/'verification.json').read_text(encoding='utf-8'))
    assert verification['passed'] and verification['gaussians'] == 1_000_000
    scene.width, scene.height = metadata['w'], metadata['h']
    assert (scene.width, scene.height) == (2048, 1152)
    scene.frames = metadata['frames']
    scene.names = [Path(frame['file_path']).stem for frame in scene.frames]
    scene.image_paths = [root / frame['file_path'] for frame in scene.frames]
    names = [p.name for p in scene.image_paths]
    scene.splits = {key: [names.index(n) for n in splits[key]] for key in ('train', 'test')}
    assert len(scene.splits['train']) == 90 and len(scene.splits['test']) == 10
    c2w = np.array([np.asarray(f['transform_matrix']) @ np.diag([1., -1., -1., 1.]) for f in scene.frames])
    ref = np.linalg.inv(c2w[scene.splits['train'][0]])
    scene.w2c = torch.tensor(np.linalg.inv(c2w) @ np.linalg.inv(ref), dtype=torch.float32, device='cuda')
    ks = []
    for frame in scene.frames:
        get = lambda key: frame.get(key, metadata[key])
        ks.append([[get('fl_x'), 0, get('cx')], [0, get('fl_y'), get('cy')], [0, 0, 1]])
    scene.ks = torch.tensor(ks, dtype=torch.float32, device='cuda')
    v = PlyData.read(teacher/'gaussians.ply')['vertex']
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().cuda()
    fields = lambda prefix, count: tensor(np.stack([v[f'{prefix}_{i}'] for i in range(count)], -1))
    means = tensor(np.stack([v[k] for k in ('x', 'y', 'z')], -1))
    scales, quats = fields('scale', 3).exp(), fields('rot', 4)
    opacity = tensor(np.array(v['opacity'])).sigmoid()
    sh = torch.cat([fields('f_dc', 3)[:, None], fields('f_rest', 45).reshape(-1, 3, 15).transpose(1, 2)[:, :3]], 1)
    rotation = tensor(ref[:3, :3])
    q = tensor(Rotation.from_matrix(ref[:3, :3]).as_quat()[[3, 0, 1, 2]])[None]
    original = {'means': means, 'scales': scales, 'quats': quats, 'opacities': opacity, 'colors': sh}
    # SH1 real basis: [-C*y, C*z, -C*x]; rotate its Cartesian coefficient vector.
    cartesian = torch.stack([-sh[:, 3], -sh[:, 1], sh[:, 2]], 1)
    rotated = torch.einsum('ij,njc->nic', rotation, cartesian)
    colors = torch.stack([sh[:, 0], -rotated[:, 1], rotated[:, 2], -rotated[:, 0]], 1)
    scene.gaussians = {'means': means @ rotation.T + tensor(ref[:3, 3]),
                       'scales': scales, 'quats': quaternion_multiply(q, quats),
                       'opacities': opacity, 'colors': colors}
    with torch.no_grad():
        transformed = render(scene.gaussians, scene, 0)[0]
        new_w2c = scene.w2c
        scene.w2c = tensor(np.linalg.inv(c2w))
        before = render(original, scene, 0)[0]
        scene.w2c = new_w2c
        rotation_mse = float((before[..., :3]-transformed[..., :3]).square().mean())
        assert rotation_mse < 1e-8, f'Coordinate/SH rotation mismatch: {rotation_mse}'
    scene.manifest = {'type': 'daz', 'scene': name, 'data_root': str(root.resolve()),
                      'teacher_ply': str((teacher/'gaussians.ply').resolve()),
                      'teacher_sha256': sha256(teacher/'gaussians.ply'),
                      'source_sh_degree': 3, 'codec_sh_degree': 1,
                      'teacher_conversion': 'truncate SH3 to SH1; no teacher optimization',
                      'reference_camera': scene.names[scene.splits['train'][0]],
                      'coordinate_render_mse': rotation_mse, 'splits': splits,
                      'source_hashes': {n: sha256(root/n) for n in ('transforms.json', 'splits.json')}}
    bounds = None
    if prepared_bounds:
        audit = json.loads((prepared_bounds/f'{name}.json').read_text(encoding='utf-8'))
        assert audit['original_teacher_sha256'] == scene.manifest['teacher_sha256']
        state = torch.load(prepared_bounds/f'{name}.pt', weights_only=True, map_location='cuda')
        mask = state['outside']
        bounds = state['origin'], state['extent']
        scene.gaussians['opacities'] = scene.gaussians['opacities'].clone()
        scene.gaussians['opacities'][mask] = 0
        scene.gaussians['means'][mask] = bounds[0]+bounds[1]/2
        scene.gaussians['scales'][mask] = .001
        scene.gaussians['quats'][mask] = means.new_tensor([1, 0, 0, 0])
        scene.gaussians['colors'][mask] = 0
        scene.manifest['bounds_audit'] = str((prepared_bounds/f'{name}.json').resolve())
        scene.manifest['transparent_outlier_placeholders'] = int(mask.sum())
    scene.finish(size, bounds, grid_power=grid_power)
    return scene


def synthetic(name, total=1_000_000, resolution=512, size=16, seed=42, grid_power=1):
    scene = Scene()
    scene.name = name
    generator = torch.Generator(device='cuda').manual_seed(seed)
    random = lambda *shape: torch.rand(*shape, device='cuda', generator=generator)
    n1, n2 = total // 3, total // 3
    plane = random(n1, 3)
    plane[:, :2] = plane[:, :2] * 4 - 2
    plane[:, 2] = 6
    floor = random(n2, 3)
    floor[:, 0] = floor[:, 0] * 4 - 2
    floor[:, 1] = 1.2
    floor[:, 2] = 2 + floor[:, 2] * 4
    sphere = F.normalize(torch.randn(total-n1-n2, 3, device='cuda', generator=generator), dim=-1)
    sphere = sphere * (.7 if seed % 2 == 0 else .5) + sphere.new_tensor([.4 if seed % 2 == 0 else -.5, .1, 4])
    means = torch.cat([plane, floor, sphere])
    rgb = torch.stack([.5+.3*torch.sin(means[:, 0]*2), .5+.3*torch.cos(means[:, 1]*2),
                       .5+.3*torch.sin(means[:, 2]*3+seed)], -1)
    colors = means.new_zeros(total, 4, 3)
    colors[:, 0] = (rgb-.5) / .28209479177387814
    quats = means.new_zeros(total, 4)
    quats[:, 0] = 1
    scene.gaussians = {'means': means, 'scales': means.new_full((total, 3), .008),
                       'quats': quats, 'opacities': means.new_full((total,), .15), 'colors': colors}
    cameras = []
    for i in range(12):
        eye = np.array([.8*math.sin(2*math.pi*i/12), .3*math.cos(2*math.pi*i/12), 0.])
        forward = np.array([0, 0, 4])-eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, -1, 0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        matrix = np.eye(4)
        matrix[:3, :3] = np.stack([right, down, forward])
        matrix[:3, 3] = -matrix[:3, :3] @ eye
        cameras.append(matrix)
    scene.w2c = torch.tensor(np.array(cameras), dtype=torch.float32, device='cuda')
    scene.width = scene.height = resolution
    scene.ks = means.new_tensor([[resolution*.8, 0, resolution/2], [0, resolution*.8, resolution/2], [0, 0, 1]])[None].repeat(12, 1, 1)
    scene.names = [f'{i:04d}' for i in range(12)]
    scene.splits = {'train': [i for i in range(12) if i not in (3, 9)], 'test': [3, 9]}
    scene.image_paths = None
    scene.manifest = {'type': 'synthetic', 'scene': name, 'seed': seed, 'geometry': 'wall, floor, sphere',
                      'codec_sh_degree': 1, 'splits': scene.splits}
    scene.finish(size, grid_power=grid_power)
    return scene
