"""Audit final metrics, checkpoint reload, latent-only decoding and latent dependence."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from data import load_daz, synthetic
from model import GaussianVAE
from runtime import psnr, render, sha256, write_json


@torch.no_grad()
def run(out, checkpoint=None, latent_only=False):
    torch.set_num_threads(4)
    checkpoint = checkpoint or out/'latest.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg, step = state['config'], state['step']
    args, architecture = cfg['arguments'], cfg['architecture']
    metrics = None if latent_only else json.loads((out/f'metrics_{step:06d}.json').read_text())
    if metrics is not None:
        assert metrics['step'] == step and metrics['full_evaluation'] and not metrics['posterior_sampled']
    grid = architecture['grid']
    assert len(grid) == 3 and len(set(grid)) == 1 and grid[0] > 0 and not architecture['decoder_skip']
    model_factory = GaussianVAE
    hierarchical = architecture.get('model_class') == 'HierarchicalGaussianVAE'
    if hierarchical:
        from hierarchical_model import HierarchicalGaussianVAE
        model_factory = HierarchicalGaussianVAE
    model_options = {'packed_fine_path': architecture.get('packed_fine_path', False),
                     'extra_fine_channels': architecture.get('extra_fine_channels', 0),
                     'query_residual_width': architecture.get('query_residual_width', 0)} if hierarchical else {}
    model = model_factory(size=grid[0], channels=architecture['channels'], width=architecture['width'],
                        query_width=architecture['query_width'], chunk=architecture['chunk'],
                        fp32_decoder=architecture.get('fp32_decoder', False),
                        grid_power=architecture.get('grid_power', 1),
                        anneal_position_anchor=architecture.get('anneal_position_anchor', False),
                        min_per_cell=architecture.get('min_per_cell', 4),
                        asinh_covariance_features=architecture.get('asinh_covariance_features', False),
                        fine_residual=architecture.get('fine_residual', False), **model_options).cuda().eval()
    model.load_state_dict(state['model'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if model.anneal_position_anchor:
        assert 0 <= float(model.position_anchor) <= 1
        if metrics is not None:
            assert metrics['position_anchor'] == float(model.position_anchor)
    if args['dataset'] == 'daz':
        bounds = Path(args['prepared_bounds']) if args['prepared_bounds'] else None
        scenes = [load_daz(s, size=grid[0], data=Path(args['data']), teachers=Path(args['teachers']),
                           prepared_bounds=bounds, grid_power=architecture.get('grid_power', 1))
                  for s in args['scenes']]
    else:
        scenes = [synthetic(f'synthetic_{i}', args['gaussians'], args['resolution'], size=grid[0], seed=42+i,
                            grid_power=architecture.get('grid_power', 1)) for i in range(2)]
    if hierarchical:
        for scene in scenes:
            scene.basic[:, 6:9] = scene.basic[:, 6:9].asinh()
            scene.manifest['encoder_covariance_features'] = 'asinh of Cholesky off-diagonal ratios'
            if args['dataset'] == 'synthetic':
                scene.height = 1152
                scene.ks[:, 1, 2] = scene.height / 2
                scene.manifest['resolution'] = [scene.width, scene.height]
    assert len(scenes) == 2
    if metrics is not None:
        assert set(metrics['summary']) == {s.name for s in scenes}
        assert {r['scene'] for r in metrics['per_view']} == {s.name for s in scenes}
    expected_manifests = {s['scene']: s for s in cfg['scenes']}
    keys = ['psnr_gt', 'psnr_teacher', 'teacher_psnr_gt', 'ssim_gt', 'depth_mae_m', 'alpha_mae']
    results = {}
    for scene in scenes:
        # Coordinate-render MSE is a numerical check, not an immutable source identifier.
        manifest = {k: v for k, v in scene.manifest.items() if k != 'coordinate_render_mse'}
        expected = {k: v for k, v in expected_manifests[scene.name].items() if k != 'coordinate_render_mse'}
        assert manifest == expected, f'Source scene changed: {scene.name}'
        assert not set(scene.splits['train']) & set(scene.splits['test'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model.encode(scene.basic, scene.ids, scene.alpha, scene.extent, sample=False)[0]
            # Serialize only latent and common coordinates; no input/encoder features.
            parts = z if model.fine_residual else (z,)
            artifact = {'z': tuple(v.cpu() for v in parts) if model.fine_residual else z.cpu(),
                        'origin': scene.origin.cpu(), 'extent': scene.extent.cpu(),
                        'total': scene.total}
            torch.save(artifact, out/f'{scene.name}_latent.pt')
            restored = torch.load(out/f'{scene.name}_latent.pt', weights_only=True, map_location='cuda')
            assert set(restored) == {'z', 'origin', 'extent', 'total'}
            restored_parts = restored['z'] if model.fine_residual else (restored['z'],)
            assert all(torch.equal(a, b) for a, b in zip(restored_parts, parts))
            decoded, logits, counts = model.decode(restored['z'], restored['origin'], restored['extent'], restored['total'])
            zero_z = tuple(torch.zeros_like(v) for v in parts) if model.fine_residual else torch.zeros_like(z)
            zero, _, _ = model.decode(zero_z, scene.origin, scene.extent, scene.total)
        assert list(parts[0].shape) == [1, architecture.get('latent_channels', architecture['channels']), *architecture.get('latent_grid', grid)]
        if model.fine_residual:
            assert list(parts[1].shape) == [1, 64, 64, 64, 64]
        assert len(decoded['means']) == scene.total == 1_000_000
        assert counts.sum()==scene.total and counts.min()>=model.min_per_cell
        assert all(torch.isfinite(v).all() for v in decoded.values())
        assert (decoded['scales'] > 0).all()
        assert ((decoded['opacities'] >= 0) & (decoded['opacities'] <= 1)).all()
        assert torch.allclose(decoded['quats'].norm(dim=-1), torch.ones_like(decoded['opacities']), atol=1e-5)
        assert ((decoded['means']>=scene.origin) & (decoded['means']<=scene.origin+scene.extent)).all()
        latent_info = {'latent_shape': [list(v.shape) for v in parts] if model.fine_residual else list(z.shape),
                       'latent_fp32_bytes': sum(v.numel()*4 for v in parts),
                       'latent_dtype': str(parts[0].dtype),
                       'latent_tensor_bytes': sum(v.numel()*v.element_size() for v in parts)}
        if latent_only:
            results[scene.name] = {**latent_info, 'gaussians': scene.total,
                                   'min_slots': int(counts.min()), 'latent_reload_exact': True}
            continue
        scene_rows = [r for r in metrics['per_view'] if r['scene']==scene.name]
        assert len(scene_rows) == sum(map(len, scene.splits.values()))
        for split, ids in scene.splits.items():
            recorded = [r for r in scene_rows if r['split']==split]
            assert len(recorded)==len(ids)
            assert {r['frame'] for r in recorded}=={scene.names[i] for i in ids}
            summary = metrics['summary'][scene.name][split]
            assert summary['views'] == len(ids)
            for key in keys:
                values = [r[key] for r in recorded]
                assert np.isfinite(values).all(), (scene.name, split, key)
                assert abs(np.mean(values)-summary[key]) < 1e-6, (scene.name, split, key)
            assert abs(min(r['psnr_gt'] for r in recorded)-summary['min_psnr_gt']) < 1e-6
            assert abs(summary['teacher_psnr_gt']-summary['psnr_gt']-summary['teacher_drop_db']) < 1e-6
            for index in ids:
                with Image.open(out/f'eval_{step:06d}'/f'{scene.name}_{scene.names[index]}_prediction.png') as image:
                    assert image.mode == 'RGB' and image.size == (scene.width, scene.height)
                    image.verify()
        rerender = []
        for index in scene.splits['train'][:3]+scene.splits['test'][:3]:
            rgb = render(decoded, scene, index)[0][..., :3].clamp(0, 1)
            zero_rgb = render(zero, scene, index)[0][..., :3].clamp(0, 1)
            target = scene.image(index)
            measured = psnr(rgb, target)
            recorded = next(r['psnr_gt'] for r in scene_rows if r['frame']==scene.names[index])
            # BF16 scatter reductions are not bitwise deterministic on this GPU.
            assert abs(measured-recorded)<.05, (measured, recorded)
            image_path = out/f'eval_{step:06d}'/f'{scene.name}_{scene.names[index]}_prediction.png'
            with Image.open(image_path) as image:
                assert image.size==(scene.width, scene.height)
                saved = torch.from_numpy(np.array(image, copy=True)).cuda().float()[None]/255
            image_mae = float((saved-rgb).abs().mean())
            assert image_mae<.002
            rerender.append({'frame': scene.names[index], 'psnr_gt': measured,
                             'saved_metric_error_db': abs(measured-recorded), 'saved_png_mae': image_mae,
                             'zero_latent_rgb_mae': float((zero_rgb-rgb).abs().mean()),
                             'zero_latent_psnr_gt': psnr(zero_rgb, target)})
        train = metrics['summary'][scene.name]['train']
        results[scene.name] = {'metric_rows_and_saved_image_dimensions_audited': len(scene_rows),
                               'reloaded_latent_render_views': rerender,
                               'source_manifest_matches_checkpoint': True,
                               'resolution': [scene.width, scene.height], 'gaussians': scene.total,
                               **latent_info,
                               'latent_dependence_observed': any(r['zero_latent_rgb_mae'] > 1e-5 for r in rerender),
                               'psnr_26_gate': train['psnr_gt']>=26,
                               'psnr_30_train_gate': train['psnr_gt']>=30,
                               'psnr_30_test_gate': metrics['summary'][scene.name]['test']['psnr_gt']>=30,
                               'teacher_drop_05_gate': train['teacher_drop_db']<=.5 if args['dataset']=='daz' else None,
                               'min_slots': int(counts.min()), 'max_slots': int(counts.max())}
    result = {'artifact_checks_passed': True, 'step': step, 'scenes': results,
              'checkpoint_sha256': sha256(checkpoint),
              'metrics_sha256': None if latent_only else sha256(out/f'metrics_{step:06d}.json'),
              'verification_code_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
              'scope': ('Checkpoint and saved latent-only decode; no quality claim' if latent_only else
                        'All metric rows, summaries and image dimensions audited; first three train/test views rerendered per scene; quality gates are separate from artifact validity; no unseen-scene generalization claim')}
    write_json(out/(f'latent_verification_{step:06d}.json' if latent_only else 'verification.json'), result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--latent-only', action='store_true')
    args = p.parse_args()
    run(args.out, args.checkpoint, args.latent_only)
