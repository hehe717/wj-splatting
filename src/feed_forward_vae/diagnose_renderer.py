"""Separate stock backward variability, tiling, and teacher/decoder conditioning."""
import argparse
import json
from pathlib import Path

import torch

from data import load_daz
from model import GaussianVAE
from runtime import render, render_reference, sha256, write_json


def measure(gaussians, scene, index, block_size=None):
    inputs = {k: v.detach().clone().requires_grad_() for k, v in gaussians.items()}
    image, alpha = (render_reference(inputs, scene, index) if block_size is None
                    else render(inputs, scene, index, block_size=block_size))
    (image.square().mean()+alpha.square().mean()).backward()
    result = (image.detach().cpu(), alpha.detach().cpu(),
              {k: v.grad.detach().cpu() for k, v in inputs.items()})
    del inputs, image, alpha
    torch.cuda.empty_cache()
    return result


def compare(reference, actual, gaussians, scene, index):
    image, alpha, gradients = reference
    other_image, other_alpha, other_gradients = actual
    difference = (image-other_image).abs()
    result = {'rgb_max_abs': float(difference[..., :3].max()),
              'depth_max_abs_m': float(difference[..., 3:].max()),
              'alpha_max_abs': float((alpha-other_alpha).abs().max()), 'gradients': {}}
    for key, expected in gradients.items():
        actual = other_gradients[key]
        error = actual-expected
        relative = float(error.double().norm()/expected.double().norm().clamp_min(1e-12))
        flat_index = int(error.abs().argmax())
        index_per_gaussian = expected[0].numel()
        gaussian_index = flat_index//index_per_gaussian
        scales = gaussians['scales'][gaussian_index]
        mean = gaussians['means'][gaussian_index]
        depth = scene.w2c[index, 2, :3] @ mean+scene.w2c[index, 2, 3]
        result['gradients'][key] = {
            'max_abs': float(error.abs().max()), 'relative_l2': relative,
            'reference_l2': float(expected.double().norm()),
            'max_error_gaussian': gaussian_index,
            'reference_gradient_at_max': float(expected.flatten()[flat_index]),
            'actual_gradient_at_max': float(actual.flatten()[flat_index]),
            'scales_m': scales.tolist(), 'scale_aspect': float(scales.max()/scales.min()),
            'quaternion': gaussians['quats'][gaussian_index].tolist(),
            'camera_depth_m': float(depth), 'opacity': float(gaussians['opacities'][gaussian_index]),
            'finite': bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())}
    result['passes_existing_tolerances'] = (
        result['rgb_max_abs'] < 1e-4 and result['depth_max_abs_m'] < 1e-4
        and result['alpha_max_abs'] < 1e-5
        and all(v['finite'] and v['max_abs'] < 1e-4 and v['relative_l2'] < 1e-3
                for v in result['gradients'].values()))
    return result


def main(args):
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = state['config']
    architecture, data_args = cfg['architecture'], cfg['arguments']
    model = GaussianVAE(channels=architecture['channels'], width=architecture['width'],
                        query_width=architecture['query_width'], chunk=architecture['chunk']).cuda().eval()
    model.load_state_dict(state['model'])
    result = {'checkpoint_step': state['step'], 'checkpoint_sha256': sha256(args.checkpoint),
              'cases': [], 'code_sha256': {p.name: sha256(p) for p in
                                         (Path(__file__), Path(__file__).with_name('runtime.py'))},
              'scope': 'One full 1M 2K frame per scene/source; detached Gaussian-property gradients, not model parameter gradients',
              'tolerances': {'rgb_max_abs': 1e-4, 'depth_max_abs_m': 1e-4, 'alpha_max_abs': 1e-5,
                             'gradient_max_abs': 1e-4, 'gradient_relative_l2': 1e-3}}
    del state
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in data_args['scenes']:
        scene = load_daz(name, data=Path(data_args['data']), teachers=Path(data_args['teachers']),
                         prepared_bounds=Path(data_args['prepared_bounds']))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            z = model.encode(scene.basic, scene.ids, scene.alpha, scene.extent, sample=False)[0]
            decoded = model.decode(z, scene.origin, scene.extent, scene.total)[0]
        for source, gaussians in [('teacher', scene.gaussians), ('decoder', decoded)]:
            baseline = measure(gaussians, scene, args.frame)
            case = {'scene': name, 'source': source, 'frame': scene.names[args.frame],
                    'gaussians': scene.total, 'resolution': [scene.width, scene.height], 'comparisons': {}}
            for label, block_size in [('stock_repeat_1', None), ('stock_repeat_2', None),
                                      ('custom_single_block', max(scene.width, scene.height)),
                                      ('custom_128_tiles', 128)]:
                actual = measure(gaussians, scene, args.frame, block_size)
                comparison = compare(baseline, actual, gaussians, scene, args.frame)
                case['comparisons'][label] = comparison
                print(json.dumps({'scene': name, 'source': source, 'comparison': label,
                                  'passes_existing_tolerances': comparison['passes_existing_tolerances'],
                                  'gradient_relative_l2': {k: v['relative_l2'] for k, v in comparison['gradients'].items()}}), flush=True)
                del actual
            result['cases'].append(case)
            write_json(args.out, result)
            del baseline
        del scene, decoded, z
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
