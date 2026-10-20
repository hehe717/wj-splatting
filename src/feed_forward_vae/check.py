"""Check pooling invariance, allocation, real encoder/decoder gradients and no skips."""
import json
from pathlib import Path

import torch

from model import GaussianVAE, allocate
from data import synthetic
from runtime import render, write_json


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    scene = synthetic('check', total=32768, resolution=128)
    model = GaussianVAE().cuda()
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        a = model.encode(scene.basic, scene.ids, scene.alpha, scene.extent, sample=False)[0]
        order = torch.randperm(scene.total, device='cuda')
        b = model.encode(scene.basic[order], scene.ids[order], scene.alpha[order], scene.extent, sample=False)[0]
    delta = float((a-b).abs().max())
    assert delta < .02, delta
    for logits in (torch.zeros(4096, device='cuda'), torch.randn(4096, device='cuda')*10):
        counts, _ = allocate(logits, 1_000_000)
        assert counts.sum() == 1_000_000 and counts.min() >= 4
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output, aux = model(scene.basic, scene.ids, scene.alpha, scene.origin, scene.extent, scene.total)
    prediction, alpha = render(output, scene, 0)
    with torch.no_grad():
        target, target_alpha = render(scene.gaussians, scene, 0)
    loss = (prediction-target).abs().mean() + .01*aux['kl'] - .01*(scene.target_p*aux['logits'].log_softmax(0)).sum()
    loss.backward()
    gradients = {name: float(p.grad.norm()) if p.grad is not None else None for name, p in model.named_parameters()}
    assert all(v is not None and v >= 0 and v < float('inf') for v in gradients.values())
    assert gradients['point.0.weight'] > 0 and gradients['output.weight'] > 0
    assert ((output['means'] >= scene.origin) & (output['means'] <= scene.origin+scene.extent)).all()
    result = {'passed': True, 'permutation_mu_max_error_bf16': delta, 'gradients': gradients,
              'render_shape': list(prediction.shape), 'gaussians': len(output['means']),
              'loss': float(loss.detach()), 'torch_peak_mib': torch.cuda.max_memory_allocated()/2**20}
    out = Path('experiments/feed_forward_vae_train_20261016')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'checks.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
