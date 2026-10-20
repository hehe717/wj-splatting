"""Compare full-frame outputs and gradients with stock gsplat, including DAZ 2K."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from data import DATA, TEACHERS, load_daz, synthetic
from runtime import MemoryMonitor, render, render_reference, sha256, write_json


def compare(scene, index, block_size):
    inputs = {k: v.detach().clone().requires_grad_() for k, v in scene.gaussians.items()}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    image, alpha = render_reference(inputs, scene, index)
    loss = image.square().mean()+alpha.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    reference_seconds = time.perf_counter()-start
    reference_peak = torch.cuda.max_memory_allocated()/2**20
    reference_image, reference_alpha = image.detach().cpu(), alpha.detach().cpu()
    gradients = {k: v.grad.detach().cpu() for k, v in inputs.items()}
    del image, alpha, loss
    for v in inputs.values():
        v.grad = None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    alternative, alternate_alpha = render(inputs, scene, index, block_size=block_size)
    (alternative.square().mean()+alternate_alpha.square().mean()).backward()
    torch.cuda.synchronize()
    tiled_seconds = time.perf_counter()-start
    tiled_peak = torch.cuda.max_memory_allocated()/2**20
    difference = (reference_image-alternative.detach().cpu()).abs()
    rgb_error = float(difference[..., :3].max())
    depth_error = float(difference[..., 3:].max())
    alpha_error = float((reference_alpha-alternate_alpha.detach().cpu()).abs().max())
    gradient_errors = {}
    for key, value in inputs.items():
        actual, expected = value.grad.detach().cpu(), gradients[key]
        error = actual-expected
        norm = float(expected.double().norm())
        gradient_errors[key] = {'max_abs': float(error.abs().max()),
                                'relative_l2': float(error.double().norm()) / max(norm, 1e-12),
                                'reference_l2': norm,
                                'finite': bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())}
    tolerances = {'rgb_max_abs': 1e-4, 'depth_max_abs_m': 1e-4, 'alpha_max_abs': 1e-5,
                  'gradient_max_abs': 1e-4, 'gradient_relative_l2': 1e-3}
    passed = (rgb_error < tolerances['rgb_max_abs'] and depth_error < tolerances['depth_max_abs_m']
              and alpha_error < tolerances['alpha_max_abs']
              and any(g['reference_l2'] > 0 for g in gradient_errors.values())
              and all(g['finite']
                      and g['max_abs'] < tolerances['gradient_max_abs']
                      and g['relative_l2'] < tolerances['gradient_relative_l2'] for g in gradient_errors.values()))
    result = {'scene': scene.name, 'frame': scene.names[index], 'passed': passed,
              'gaussians': scene.total, 'resolution': [scene.width, scene.height],
              'rgb_max_abs_error': rgb_error, 'depth_max_abs_error_m': depth_error,
              'alpha_max_abs_error': alpha_error, 'gradient_errors': gradient_errors,
              'tolerances': tolerances, 'block_size': block_size,
              'blocks': math.ceil(scene.width/block_size)*math.ceil(scene.height/block_size),
              'reference_seconds': reference_seconds, 'tiled_seconds': tiled_seconds,
              'reference_torch_peak_allocated_mib': reference_peak,
              'tiled_torch_peak_allocated_mib': tiled_peak,
              'source_manifest': scene.manifest}
    del inputs, alternative, alternate_alpha
    torch.cuda.empty_cache()
    return result


def main(args):
    torch.set_num_threads(4)
    out = args.out or Path('experiments/feed_forward_vae_train_20261016') / (
        'renderer_check_daz.json' if args.dataset == 'daz' else 'renderer_check.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    block_size = args.block_size or (128 if args.dataset == 'daz' else 32)
    assert block_size > 0 and block_size % 16 == 0, 'Blocks must align with gsplat 16-pixel tiles'
    monitor = MemoryMonitor()
    result = {'passed': False, 'dataset': args.dataset, 'scenes': [],
              'projection': 'full-camera projection shared by every raster block',
              'scope': 'One complete frame per scene; all input Gaussians and all property gradients; not every camera or arbitrary decoder output',
              'code_sha256': {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name('runtime.py'))}}
    try:
        names = args.scenes if args.dataset == 'daz' else ['renderer_check']
        for name in names:
            scene = (load_daz(name, data=args.data, teachers=args.teachers, prepared_bounds=args.prepared_bounds)
                     if args.dataset == 'daz' else synthetic(name, total=32768, resolution=128))
            assert 0 <= args.frame < len(scene.names)
            row = compare(scene, args.frame, block_size)
            result['scenes'].append(row)
            write_json(out, result)
            print(json.dumps(row), flush=True)
            del scene
            torch.cuda.empty_cache()
        result['passed'] = all(row['passed'] for row in result['scenes'])
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        result['memory'] = monitor.stats()
        monitor.stop.set()
        write_json(out, result)
    assert result['passed'], f'Renderer mismatch; see {out}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['synthetic', 'daz'], default='synthetic')
    parser.add_argument('--scenes', nargs='+', default=['apartment', 'street'])
    parser.add_argument('--frame', type=int, default=0, help='Index in transforms.json, not a crop')
    parser.add_argument('--block-size', type=int)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--teachers', type=Path, default=TEACHERS)
    parser.add_argument('--prepared-bounds', type=Path)
    parser.add_argument('--out', type=Path)
    main(parser.parse_args())
