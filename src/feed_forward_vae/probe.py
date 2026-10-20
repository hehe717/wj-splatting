"""Inspect decoded scene attributes without constructing raster intersection lists."""
import json
from pathlib import Path

import torch

from data import load_daz
from model import GaussianVAE
from runtime import fully_fused_projection, write_json


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    root = Path('experiments/feed_forward_vae_train_20261016')
    state = torch.load(root/'daz_scratch/latest.pt', map_location='cpu', weights_only=False)
    model = GaussianVAE().cuda().eval()
    model.load_state_dict(state['model'])
    result = {'step': state['step'], 'scenes': {}}
    for name in ('apartment', 'street'):
        scene = load_daz(name, prepared_bounds=root/'bounds_audit')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output, aux = model(scene.basic, scene.ids, scene.alpha, scene.origin, scene.extent, scene.total, sample=False)
        quantiles = lambda t: torch.quantile(t.flatten(), t.new_tensor([0, .5, .9, .99, 1])).tolist()
        radii, means2d, depths, conics, _ = fully_fused_projection(
            output['means'], None, output['quats'], output['scales'], scene.w2c[67:68], scene.ks[67:68],
            scene.width, scene.height, packed=False, near_plane=.01, opacities=output['opacities'])
        result['scenes'][name] = {'scale_quantiles_m': quantiles(output['scales']),
                                  'opacity_quantiles': quantiles(output['opacities']),
                                  'radius_quantiles_px': quantiles(radii.float()),
                                  'depth_quantiles': quantiles(depths),
                                  'latent_range': [float(aux['mu'].min()), float(aux['mu'].max())]}
        del scene, output, aux
        torch.cuda.empty_cache()
    write_json(root/f'decoder_probe_{state["step"]}.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
