"""Audit outlier removal against every original SH1 render before creating codec inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
import torch

from data import DATA, load_daz
from runtime import psnr, render, write_json


@torch.no_grad()
def run(out):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('apartment', 'street'):
        scene = load_daz(name)
        meta = json.loads((DATA/name/'transforms.json').read_text())
        frame = meta['frames'][scene.splits['train'][0]]
        ref = np.linalg.inv(np.asarray(frame['transform_matrix']) @ np.diag([1., -1., -1., 1.]))
        vertices = PlyData.read(DATA/name/'points3d.ply')['vertex']
        xyz = np.stack([vertices[k] for k in ('x', 'y', 'z')], -1) @ ref[:3, :3].T + ref[:3, 3]
        lo, hi = xyz.min(0), xyz.max(0)
        center = torch.tensor((lo+hi)/2, dtype=torch.float32, device='cuda')
        base = float((hi-lo).max())
        original = scene.gaussians
        attempts = []
        accepted = None
        for factor in (1.1, 1.5, 2., 3., 4., 8.):
            extent = center.new_full((3,), base*factor+.002)
            origin = center-extent/2
            outside = ((original['means']<origin) | (original['means']>=origin+extent)).any(-1)
            cleaned = {k: value.clone() for k, value in original.items()}
            cleaned['opacities'][outside] = 0
            cleaned['means'][outside] = center
            cleaned['scales'][outside] = .001
            cleaned['quats'][outside] = center.new_tensor([1, 0, 0, 0])
            cleaned['colors'][outside] = 0
            rows = []
            # Bounds selection uses train cameras only. Test views are audited after selection.
            for index in scene.splits['train']:
                old_rgb = render(original, scene, index)[0][..., :3].clamp(0, 1)
                new_rgb = render(cleaned, scene, index)[0][..., :3].clamp(0, 1)
                gt = scene.image(index)
                rows.append({'split': 'train', 'frame': scene.names[index],
                             'old_psnr_gt': psnr(old_rgb, gt), 'new_psnr_gt': psnr(new_rgb, gt),
                             'render_psnr': psnr(new_rgb, old_rgb),
                             'render_mae': float((new_rgb-old_rgb).abs().mean())})
                if rows[-1]['render_mae'] > 1e-4 or rows[-1]['old_psnr_gt']-rows[-1]['new_psnr_gt'] > .01:
                    break
            passed = len(rows)==len(scene.splits['train'])
            attempt = {'factor': factor, 'side_m': float(extent[0]), 'outside_gaussians': int(outside.sum()),
                       'passed_train': passed, 'views_checked': len(rows),
                       'max_render_mae': max(r['render_mae'] for r in rows),
                       'max_psnr_drop_db': max(r['old_psnr_gt']-r['new_psnr_gt'] for r in rows)}
            attempts.append(attempt)
            print(json.dumps({'scene': name, **attempt}), flush=True)
            if passed:
                accepted = (cleaned, origin, extent, outside, rows)
                break
        assert accepted is not None, 'No compact bounds passed the original-render fidelity audit'
        cleaned, origin, extent, outside, rows = accepted
        for index in scene.splits['test']:
            old_rgb = render(original, scene, index)[0][..., :3].clamp(0, 1)
            new_rgb = render(cleaned, scene, index)[0][..., :3].clamp(0, 1)
            gt = scene.image(index)
            rows.append({'split': 'test', 'frame': scene.names[index], 'old_psnr_gt': psnr(old_rgb, gt),
                         'new_psnr_gt': psnr(new_rgb, gt), 'render_psnr': psnr(new_rgb, old_rgb),
                         'render_mae': float((new_rgb-old_rgb).abs().mean())})
        result = {'scene': name, 'origin': origin.tolist(), 'extent': extent.tolist(),
                  'original_teacher_sha256': scene.manifest['teacher_sha256'],
                  'selection': 'train point-cloud bounding cube; factor selected using all 90 train views',
                  'tolerance': {'per_view_render_mae_max': 1e-4, 'per_view_gt_psnr_drop_max_db': .01},
                  'outside_count': int(outside.sum()), 'total_slots': scene.total,
                  'handling': 'outliers replaced by zero-opacity placeholders; original PLY unchanged',
                  'attempts': attempts, 'per_view': rows}
        write_json(out/f'{name}.json', result)
        torch.save({'outside': outside.cpu(), 'origin': origin.cpu(), 'extent': extent.cpu()}, out/f'{name}.pt')
        del scene, original, cleaned, accepted
        torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args().out)
