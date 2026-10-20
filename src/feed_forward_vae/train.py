"""Train and evaluate a genuine Gaussian VAE, with resumable measured experiments."""
import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
import lpips

from data import DATA, TEACHERS, load_daz, synthetic
from model import GaussianVAE
from geometry import GeometryTargets
from set_reconstruction import GaussianSetTargets
from transport import CellTransportTargets
from runtime import CUDA_BINARY, MemoryMonitor, psnr, render, save_rgb, sha256, ssim, write_json


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError('must be finite and nonnegative')
    return number


def make_scenes(args):
    if args.dataset == 'daz':
        return [load_daz(name, size=args.grid_size, data=args.data, teachers=args.teachers,
                         prepared_bounds=args.prepared_bounds, grid_power=args.grid_power)
                for name in args.scenes]
    return [synthetic(f'synthetic_{i}', args.gaussians, args.resolution, size=args.grid_size,
                      seed=42+i, grid_power=args.grid_power) for i in range(2)]


@torch.no_grad()
def evaluate(model, scenes, out, step, full=False, sampled=False):
    model.eval()
    directory = out / f'eval_{step:06d}{"_sample" if sampled else ""}'
    directory.mkdir(exist_ok=True)
    rows, diagnostics = [], {}
    for scene in scenes:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output, aux = model(scene.basic, scene.ids, scene.alpha, scene.origin, scene.extent,
                                scene.total, sample=sampled)
        assert len(output['means']) == scene.total
        assert all(torch.isfinite(v).all() for v in output.values())
        counts = aux['counts']
        scale_quantiles = torch.quantile(output['scales'].flatten(), output['scales'].new_tensor([.5, .99]))
        diagnostics[scene.name] = {'kl': float(aux['kl']), 'mu_std': float(aux['mu'].std()),
                                   'posterior_std_mean': float((.5*aux['logvar']).exp().mean()),
                                   'max_gaussians_per_cell': int(counts.max()),
                                   'min_gaussians_per_cell': int(counts.min()),
                                   'scale_q50_m': float(scale_quantiles[0]),
                                   'scale_q99_m': float(scale_quantiles[1]),
                                   'opacity_mean': float(output['opacities'].mean()),
                                   'active_opacity_gt_001': int((output['opacities']>.01).sum())}
        if model.fine_residual:
            diagnostics[scene.name]['fine_kl'] = float(aux['fine_kl'])
        for split, ids in scene.splits.items():
            selected = ids if full else ids[:3]
            for index in selected:
                teacher, teacher_alpha = render(scene.gaussians, scene, index)
                prediction, alpha = render(output, scene, index)
                rgb = prediction[..., :3].clamp(0, 1)
                teacher_rgb = teacher[..., :3].clamp(0, 1)
                gt = scene.image(index) if scene.image_paths else teacher_rgb
                mask = (teacher_alpha[..., 0]>.5) & (teacher[..., 3]>0)
                depth = (prediction[..., 3]-teacher[..., 3]).abs()[mask].mean()
                row = {'scene': scene.name, 'split': split, 'frame': scene.names[index],
                       'psnr_gt': psnr(rgb, gt), 'psnr_teacher': psnr(rgb, teacher_rgb),
                       'teacher_psnr_gt': psnr(teacher_rgb, gt), 'ssim_gt': float(ssim(rgb, gt)),
                       'depth_mae_m': float(depth), 'alpha_mae': float((alpha-teacher_alpha).abs().mean())}
                rows.append(row)
                if index in scene.splits['train'][:3] + scene.splits['test'][:3] or full:
                    prefix = directory / f'{scene.name}_{scene.names[index]}'
                    save_rgb(str(prefix)+'_prediction.png', rgb)
                    if index in scene.splits['train'][:3] + scene.splits['test'][:3]:
                        save_rgb(str(prefix)+'_teacher.png', teacher_rgb)
                        save_rgb(str(prefix)+'_gt.png', gt)
        del output, aux
    keys = ['psnr_gt', 'psnr_teacher', 'teacher_psnr_gt', 'ssim_gt', 'depth_mae_m', 'alpha_mae']
    summary = {}
    for scene in scenes:
        summary[scene.name] = {}
        for split in ('train', 'test'):
            subset = [r for r in rows if r['scene']==scene.name and r['split']==split]
            means = {k: float(np.mean([r[k] for r in subset])) for k in keys}
            means['min_psnr_gt'] = min(r['psnr_gt'] for r in subset)
            means['views'] = len(subset)
            means['teacher_drop_db'] = means['teacher_psnr_gt']-means['psnr_gt']
            summary[scene.name][split] = means
    result = {'step': step, 'full_evaluation': full, 'posterior_sampled': sampled,
              'summary': summary, 'diagnostics': diagnostics, 'per_view': rows}
    if model.anneal_position_anchor:
        result['position_anchor'] = float(model.position_anchor)
    write_json(out / f'metrics_{step:06d}{"_sample" if sampled else ""}.json', result)
    print(json.dumps({'evaluation': summary, 'step': step}), flush=True)
    model.train()
    return result


@torch.no_grad()
def evaluate_teachers(scenes, out):
    rows = []
    for scene in scenes:
        for split, ids in scene.splits.items():
            for index in ids:
                image = render(scene.gaussians, scene, index)[0][..., :3].clamp(0, 1)
                gt = scene.image(index)
                rows.append({'scene': scene.name, 'split': split, 'frame': scene.names[index],
                             'psnr': psnr(image, gt), 'ssim': float(ssim(image, gt))})
                if index == ids[0]:
                    save_rgb(out/f'{scene.name}_{split}_teacher.png', image)
                    save_rgb(out/f'{scene.name}_{split}_gt.png', gt)
        summary = {s: float(np.mean([r['psnr'] for r in rows if r['scene']==scene.name and r['split']==s]))
                   for s in ('train', 'test')}
        print(json.dumps({'teacher': scene.name, 'psnr': summary}), flush=True)
    write_json(out/'teacher_metrics.json', {'per_view': rows})


def run(args, model_factory=GaussianVAE):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists() and not args.resume:
        raise ValueError('Run exists; use --resume or another output directory')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    monitor = MemoryMonitor()
    print(json.dumps({'loading': args.dataset, 'memory': monitor.initial}), flush=True)
    scenes = make_scenes(args)
    for scene in scenes:
        scene.render_debug_path = out/'render_workspace.json'
    config = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'scenes': [s.manifest for s in scenes], 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(), 'cuda_binary': CUDA_BINARY,
              'code_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
              'limitations': ['Codec reconstruction only; teacher-derived common AABB',
                              'Target Gaussian training; DA3 initial-distribution mixing not tested',
                              'Two-scene overfit is not unseen-scene generalization'],
              'loss': 'RGB L1 + .2(1-SSIM) + .1LPIPS + .1normalized depth + .05alpha + .01allocation CE + beta KL',
               'architecture': {'grid': [args.grid_size] * 3, 'channels': args.channels, 'width': args.width,
                               'query_width': args.query_width, 'chunk': args.chunk, 'decoder_skip': False,
                               'fp32_decoder': args.fp32_decoder, 'grid_power': args.grid_power,
                               'anneal_position_anchor': args.position_anchor_steps > 0,
                               'min_per_cell': args.min_per_cell,
                               'asinh_covariance_features': args.asinh_covariance_features,
                               'fine_residual': args.fine_residual}}
    if model_factory is not GaussianVAE:
        config['architecture']['model_class'] = model_factory.__name__
        config['architecture']['latent_grid'] = [args.grid_size // 4] * 3
        config['architecture']['latent_scalars'] = (args.grid_size // 4)**3 * args.channels
        config['architecture']['encoder_decoder_skip'] = False
    if args.fine_residual:
        config['loss'] += '; + beta mean(KL_fine), logged separately'
    if getattr(args, 'packed_fine_path', False):
        config['architecture']['packed_fine_path'] = True
    extra_fine_channels = getattr(args, 'extra_fine_channels', 0)
    query_residual_width = getattr(args, 'query_residual_width', 0)
    if query_residual_width:
        config['architecture']['query_residual_width'] = query_residual_width
    if extra_fine_channels:
        config['architecture']['extra_fine_channels'] = extra_fine_channels
        config['architecture']['latent_channels'] = args.channels + 8 * extra_fine_channels
        config['architecture']['latent_scalars'] = (args.grid_size // 4)**3 * config['architecture']['latent_channels']
    set_weight = getattr(args, 'set_reconstruction_weight', 0.)
    if set_weight:
        config['set_reconstruction'] = {'weight': set_weight, 'matching': 'within-cell Morton rank quantiles',
            'position': 1., 'log_covariance_divided_by_10': .1, 'sh_mse_divided_by_4pi': .1,
            'opacity': .1, 'empty_opacity': 1., 'allocation_target': 'nontransparent teacher point counts'}
    assert args.position_anchor_steps >= 0
    position_anchor_start = getattr(args, 'position_anchor_start', 0)
    assert position_anchor_start >= 0
    config['position_anchor_schedule'] = {'steps': args.position_anchor_steps,
                                         'formula': 'max(0, 1 - completed_step / steps)',
                                         'new_run_initial_anchor': 1.,
                                         'checkpoint_buffer_used_at_inference': True}
    if position_anchor_start:
        config['position_anchor_schedule'].update(start_step=position_anchor_start,
            formula='max(0, 1 - max(0, completed_step - start_step) / steps)')
    config['geometry_loss'] = {'depth_weight': .1,
                              'depth_normalization': 'cell_diagonal' if args.stabilize_geometry else 'aabb_diagonal',
                              'scale_weight': .02 if args.stabilize_geometry else 0.,
                              'scale_formula': 'mean(relu(log(scale / (.02 * cell_geometric_size))) ** 2)'}
    reference_grid = getattr(args, 'geometry_reference_grid', args.grid_size)
    allocation_weight = getattr(args, 'allocation_weight', .01)
    config['geometry_loss']['reference_cell'] = f'extent / {reference_grid}; fixed physical loss normalization'
    config['allocation_weight'] = allocation_weight
    if allocation_weight != .01:
        config['loss'] = config['loss'].replace('.01allocation CE', f'{allocation_weight:g}allocation CE')
    if args.stabilize_geometry:
        config['loss'] += '; depth normalized by cell diagonal; + .02scale soft penalty'
    config['geometry_warmup'] = {'weight': args.geometry_weight, 'samples': args.geometry_samples,
                                 'matching': 'unordered bidirectional nearest neighbors; loss only',
                                 'covariance_weight': args.geometry_covariance_weight,
                                 'mask_empty_cells': args.mask_empty_geometry,
                                 'empty_opacity_weight': 1. if args.mask_empty_geometry else 0.}
    config['cell_transport'] = {'weight': args.transport_weight, 'cells_per_step': 64, 'points_per_cell': 128,
                                'matching': 'exact within-cell sampled bijection; position loss only',
                                'sampling': 'teacher alpha-mass cells and points; uniform predicted points'}
    if args.pretrained:
        config['pretrained_sha256'] = sha256(args.pretrained)
    if args.resume:
        old = json.loads((out/'config.json').read_text(encoding='utf-8'))
        assert old['scenes'] == config['scenes'], 'Source scenes changed'
        old['architecture'].setdefault('fp32_decoder', False)
        old['architecture'].setdefault('grid_power', 1)
        old['architecture'].setdefault('anneal_position_anchor', False)
        old['architecture'].setdefault('min_per_cell', 4)
        old['architecture'].setdefault('asinh_covariance_features', False)
        old['architecture'].setdefault('fine_residual', False)
        assert old['architecture'] == config['architecture'], 'Codec architecture changed'
        assert old['arguments'].get('stabilize_geometry', False) == args.stabilize_geometry, 'Geometry loss changed'
        assert old['arguments'].get('geometry_weight', 0.) == args.geometry_weight, 'Geometry weight changed'
        assert old['arguments'].get('geometry_covariance_weight', .02) == args.geometry_covariance_weight, 'Geometry covariance weight changed'
        assert old['arguments'].get('geometry_samples', 16384) == args.geometry_samples, 'Geometry samples changed'
        assert old['arguments'].get('mask_empty_geometry', False) == args.mask_empty_geometry, 'Geometry occupancy changed'
        assert old['arguments'].get('transport_weight', 0.) == args.transport_weight, 'Transport weight changed'
        assert old['arguments'].get('set_reconstruction_weight', 0.) == set_weight, 'Set reconstruction weight changed'
        assert old['arguments'].get('position_anchor_steps', 0) == args.position_anchor_steps, 'Position anchor schedule changed'
        assert old['arguments'].get('position_anchor_start', 0) == position_anchor_start, 'Position anchor start changed'
        assert old['arguments'].get('geometry_reference_grid', args.grid_size) == reference_grid, 'Geometry reference grid changed'
        assert old['arguments'].get('allocation_weight', .01) == allocation_weight, 'Allocation weight changed'
        write_json(out/f'resume_{int(time.time())}.json', config)
    else:
        write_json(out/'config.json', config)
    snapshot = out / ('code' if not args.resume else f'code_resume_{int(time.time())}')
    snapshot.mkdir(exist_ok=True)
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, snapshot/source.name)
    if args.prepare_only:
        evaluate_teachers(scenes, out)
        write_json(out/'status.json', {'status': 'teacher_evaluation_complete', 'memory': monitor.stats()})
        monitor.stop.set()
        return
    model_options = {'packed_fine_path': True} if getattr(args, 'packed_fine_path', False) else {}
    if extra_fine_channels:
        model_options['extra_fine_channels'] = extra_fine_channels
    if query_residual_width:
        model_options['query_residual_width'] = query_residual_width
    model = model_factory(size=args.grid_size, channels=args.channels, width=args.width, query_width=args.query_width,
                        chunk=args.chunk, fp32_decoder=args.fp32_decoder, grid_power=args.grid_power,
                        anneal_position_anchor=args.position_anchor_steps > 0, min_per_cell=args.min_per_cell,
                        asinh_covariance_features=args.asinh_covariance_features,
                        fine_residual=args.fine_residual, **model_options).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    begin_step, elapsed_before = 0, 0.
    resume_rng = None
    if args.resume:
        state = torch.load(out/'latest.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        if model.fine_residual:
            model.set_fine_rng_state(state['rng_fine'])
        optimizer.load_state_dict(state['optimizer'])
        begin_step, elapsed_before = state['step'], state['elapsed_seconds']
        resume_rng = state['rng_cpu'], state['rng_cuda'], state['rng_python']
        monitor.peak = max(monitor.peak, state['memory']['device_peak_used_mib'])
        del state
    elif args.pretrained:
        state = torch.load(args.pretrained, map_location='cpu', weights_only=False)
        if 'cells' in model.state_dict():
            state['model']['cells'] = model.cells.detach().cpu()
        else:
            state['model'].pop('cells', None)
        if model.anneal_position_anchor:
            state['model']['position_anchor'] = model.position_anchor.detach().cpu()
        if model.asinh_covariance_features:
            for key in ('cov_feature_mean', 'cov_feature_std', 'cov_feature_projection.weight'):
                state['model'].setdefault(key, model.state_dict()[key].detach().cpu())
        model.load_state_dict(state['model'])
        del state
    if not args.resume:
        # Training Gaussian inputs only; no test RGB used in normalization.
        count = sum(len(s.basic) for s in scenes)
        mean = sum(s.basic.double().sum(0) for s in scenes) / count
        variance = sum((s.basic.double()-mean).square().sum(0) for s in scenes) / count
        model.feature_mean.copy_(mean.float())
        model.feature_std.copy_(variance.sqrt().float().clamp_min(.1))
        if model.asinh_covariance_features:
            mean = sum(s.basic[:, 6:9].asinh().double().sum(0) for s in scenes) / count
            variance = sum((s.basic[:, 6:9].asinh().double()-mean).square().sum(0) for s in scenes) / count
            model.cov_feature_mean.copy_(mean.float())
            model.cov_feature_std.copy_(variance.sqrt().float().clamp_min(.1))
    if args.evaluate_only:
        if resume_rng is not None:
            torch.set_rng_state(resume_rng[0])
            torch.cuda.set_rng_state(resume_rng[1])
            random.setstate(resume_rng[2])
        evaluate(model, scenes, out, begin_step, full=True)
        evaluate(model, scenes, out, begin_step, sampled=True)
        write_json(out/f'evaluation_status_{begin_step:06d}.json',
                   {'status': 'evaluation_complete', 'step': begin_step, 'memory': monitor.stats()})
        monitor.stop.set()
        return
    geometry_targets = {s.name: GeometryTargets(s.gaussians, s.extent / reference_grid,
                                               samples=args.geometry_samples,
                                               covariance_weight=args.geometry_covariance_weight,
                                               occupied_cells=(s.target_p > 0) if args.mask_empty_geometry else None)
                        for s in scenes} if args.geometry_weight else {}
    transport_targets = {s.name: CellTransportTargets(s.gaussians, s.ids, s.extent / model.size)
                         for s in scenes} if args.transport_weight else {}
    set_targets = {s.name: GaussianSetTargets(s, model) for s in scenes} if set_weight else {}
    perceptual = lpips.LPIPS(net='alex').cuda().eval()
    perceptual.requires_grad_(False)
    # LPIPS construction consumes CPU RNG; restore only after initialization.
    if resume_rng is not None:
        torch.set_rng_state(resume_rng[0])
        torch.cuda.set_rng_state(resume_rng[1])
        random.setstate(resume_rng[2])
    begin = time.time()
    model.train()

    def image_loss(pred, alpha, target, target_alpha, extent):
        rgb, trgb = pred[..., :3], target[..., :3].clamp(0, 1)
        l1 = F.l1_loss(rgb, trgb)
        structure = 1-ssim(rgb, trgb)
        percept = perceptual(rgb.permute(0, 3, 1, 2), trgb.permute(0, 3, 1, 2), normalize=True).mean()
        mask = (target_alpha[..., 0]>.5) & (target[..., 3]>0)
        depth_scale = (extent / reference_grid).norm() if args.stabilize_geometry else extent.norm()
        depth = (pred[..., 3]-target[..., 3]).abs()[mask].mean() / depth_scale
        alpha_loss = F.l1_loss(alpha, target_alpha)
        loss = l1 + .2*structure + .1*percept + .1*depth + .05*alpha_loss
        return loss, torch.stack([l1, structure, percept, depth, alpha_loss])

    def save(step):
        state = {'step': step, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(),
                 'rng_python': random.getstate(), 'elapsed_seconds': elapsed_before+time.time()-begin,
                 'memory': monitor.stats(), 'config': config}
        if model.fine_residual:
            state['rng_fine'] = model.get_fine_rng_state()
        torch.save(state, out/'latest.pt.tmp')
        (out/'latest.pt.tmp').replace(out/'latest.pt')
        if args.stabilize_geometry and step % args.eval_every == 0:
            shutil.copy2(out/'latest.pt', out/f'checkpoint_{step:06d}.pt')

    try:
        if begin_step == 0:
            if model_factory is not GaussianVAE:
                save(0)
            evaluate(model, scenes, out, 0, full=(model_factory is not GaussianVAE and args.dataset == 'daz'))
        end = min(args.steps, args.stop_after or args.steps)
        for step in range(begin_step, end):
            start = time.time()
            if model.anneal_position_anchor:
                model.position_anchor.fill_(max(0., 1 - max(0, step + 1 - position_anchor_start) / args.position_anchor_steps))
            scene = scenes[step % len(scenes)]
            index = random.choice(scene.splits['train'])
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                target, target_alpha = render(scene.gaussians, scene, index)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output, aux = model(scene.basic, scene.ids, scene.alpha, scene.origin, scene.extent,
                                    scene.total, sample=True)
            log_step = (step == begin_step or (step+1) % args.log_every == 0
                        or (args.stabilize_geometry and step % args.log_every == 0))
            if step < 5 or log_step:
                write_json(out/'render_input.json', {'step': step+1, 'scene': scene.name,
                           'frame': scene.names[index],
                           'scale_max_m': float(output['scales'].detach().max()),
                           'scale_mean_m': float(output['scales'].detach().mean()),
                           'opacity_mean': float(output['opacities'].detach().mean()),
                           'latent_abs_max': float(aux['mu'].detach().abs().max()),
                           'max_cell_count': int(aux['counts'].max())})
            prediction, alpha = render(output, scene, index)
            reconstruction, components = checkpoint(image_loss, prediction, alpha, target, target_alpha,
                                                     scene.extent, use_reentrant=False)
            allocation = -(scene.target_p * aux['logits'].log_softmax(0)).sum()
            beta = args.beta * min(1., max(0., (step / args.steps - .1) / .2))
            loss = reconstruction + allocation_weight*allocation + beta*aux['kl']
            if model.fine_residual:
                loss = loss + beta*aux['fine_kl']
            geometry_loss = loss.new_zeros(())
            geometry_components = {}
            if args.geometry_weight:
                geometry_loss, geometry_components = geometry_targets[scene.name].loss(output, aux['counts'])
                loss = loss + args.geometry_weight * geometry_loss
            transport_loss = loss.new_zeros(())
            transport_components = {}
            if args.transport_weight:
                transport_loss, transport_components = transport_targets[scene.name].loss(output, aux['counts'])
                loss = loss + args.transport_weight * transport_loss
            set_loss = loss.new_zeros(())
            set_components = {}
            if set_weight:
                set_loss, set_components = set_targets[scene.name].loss(output, aux['counts'])
                loss = loss + set_weight * set_loss
            scale_penalty = loss.new_zeros(())
            if args.stabilize_geometry:
                threshold = .02 * (scene.extent / reference_grid).prod().pow(1/3)
                scale_penalty = .02 * torch.relu((output['scales'] / threshold).log()).square().mean()
                loss = loss + scale_penalty
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step+1}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            encoder_grad = float(model.point[0].weight.grad.norm())
            decoder_grad = float(model.output.weight.grad.norm())
            optimizer.step()
            torch.cuda.synchronize()
            if log_step:
                scale_quantiles = torch.quantile(output['scales'].detach().flatten(),
                                                output['scales'].new_tensor([.5, .99]))
                row = {'step': step+1, 'scene': scene.name, 'frame': scene.names[index],
                       'loss': float(loss.detach()), 'l1': float(components[0].detach()),
                       'ssim_loss': float(components[1].detach()), 'lpips': float(components[2].detach()),
                       'depth': float(components[3].detach()), 'alpha': float(components[4].detach()),
                       'scale_penalty': float(scale_penalty.detach()),
                       'scale_q50_m': float(scale_quantiles[0]), 'scale_q99_m': float(scale_quantiles[1]),
                       'allocation_ce': float(allocation.detach()), 'kl': float(aux['kl'].detach()),
                       'beta': beta, 'grad_norm': float(norm), 'encoder_gradient': encoder_grad,
                       'decoder_gradient': decoder_grad,
                       'psnr_teacher': psnr(prediction[..., :3].detach().clamp(0, 1), target[..., :3].clamp(0, 1)),
                       'seconds': time.time()-start, 'elapsed_seconds': elapsed_before+time.time()-begin,
                       'memory': monitor.stats()}
                row['geometry'] = {k: float(v.detach()) for k, v in geometry_components.items()}
                row['transport'] = {k: float(v.detach()) for k, v in transport_components.items()}
                if set_weight:
                    row['set_reconstruction'] = {k: float(v) for k, v in set_components.items()}
                if model.fine_residual:
                    row['fine_kl'] = float(aux['fine_kl'].detach())
                if model.anneal_position_anchor:
                    row['position_anchor'] = float(model.position_anchor)
                if model.asinh_covariance_features:
                    row['cov_feature_projection_grad_norm'] = float(model.cov_feature_projection.weight.grad.norm())
                    row['cov_feature_projection_weight_norm'] = float(model.cov_feature_projection.weight.detach().norm())
                with (out/'train.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row)+'\n')
                print(json.dumps(row), flush=True)
                write_json(out/'status.json', {'status': 'running', **row})
            del loss, reconstruction, allocation, scale_penalty, geometry_loss, geometry_components, transport_loss, transport_components, components, prediction, alpha, output, aux, target, target_alpha
            del set_loss, set_components
            # Tile-intersection workspaces vary substantially by camera. On Windows
            # cached allocations can spill into system RAM before CUDA reports OOM.
            torch.cuda.empty_cache()
            if step+1 in (1, 10):
                save(step+1)
            if (step+1) % args.eval_every == 0 or step+1 == end:
                save(step+1)
                evaluate(model, scenes, out, step+1, full=(step+1==args.steps))
        save(end)
        if end == args.steps:
            evaluate(model, scenes, out, end, sampled=True)
        write_json(out/'status.json', {'status': 'complete' if end==args.steps else 'checkpointed',
                                      'step': end, 'memory': monitor.stats(),
                                      'elapsed_seconds': elapsed_before+time.time()-begin})
    except Exception:
        failure = {'status': 'failed', 'traceback': traceback.format_exc(), 'memory': monitor.stats()}
        write_json(out/'error.json', failure)
        write_json(out/'status.json', failure)
        raise
    finally:
        monitor.stop.set()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['synthetic', 'daz'], default='synthetic')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--teachers', type=Path, default=TEACHERS)
    p.add_argument('--prepared-bounds', type=Path)
    p.add_argument('--scenes', nargs='+', default=['apartment', 'street'])
    p.add_argument('--gaussians', type=int, default=1_000_000)
    p.add_argument('--resolution', type=int, default=512)
    p.add_argument('--grid-size', type=int, default=16)
    p.add_argument('--grid-power', type=int, choices=(1, 2), default=1)
    p.add_argument('--min-per-cell', type=positive_int, default=4)
    p.add_argument('--position-anchor-steps', type=int, default=0)
    p.add_argument('--channels', type=int, default=128)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--query-width', type=int, default=64)
    p.add_argument('--chunk', type=int, default=65536)
    p.add_argument('--fp32-decoder', action='store_true')
    p.add_argument('--asinh-covariance-features', action='store_true')
    p.add_argument('--fine-residual', action='store_true')
    p.add_argument('--geometry-weight', type=float, default=0.)
    p.add_argument('--geometry-covariance-weight', type=nonnegative_float, default=.02)
    p.add_argument('--geometry-samples', type=int, default=16384)
    p.add_argument('--mask-empty-geometry', action='store_true')
    p.add_argument('--transport-weight', type=float, default=0.)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--stop-after', type=int)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--beta', type=float, default=1e-4)
    p.add_argument('--stabilize-geometry', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--pretrained', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--evaluate-only', action='store_true')
    run(p.parse_args())
