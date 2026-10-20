"""CPU checks for the successful 4000-commit block VAE and decoder export.

Usage: python src/feed_forward_vae/verify_codec.py --run PATH --out PATH.json
This verifies saved model compatibility; it does not train or render images.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch

from codec_model import ConditionalGeometryBlockVAE, export_decoder, load_decoder


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@torch.no_grad()
def verify(run, out):
    run, out = Path(run).resolve(), Path(out).resolve()
    assert not out.exists(), 'Choose a new output path to preserve previous verification'
    torch.set_num_threads(4)
    checkpoint_path, decoder_path = run / 'checkpoint_004000.pt', run / 'decoder_only.pt'
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert saved['step'] == saved['actual_optimizer_commits'] == 4000
    assert all(int(state['step']) == 4000 for state in saved['optimizer']['state'].values())
    assert all(bool(torch.isfinite(value).all()) for state in saved['optimizer']['state'].values()
               for value in state.values() if isinstance(value, torch.Tensor))
    model = ConditionalGeometryBlockVAE().eval()
    model.load_state_dict(saved['model'], strict=True)
    assert all(bool(torch.isfinite(value).all()) for value in model.state_dict().values())
    decoder = load_decoder(decoder_path).eval()
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in decoder.state_dict().items())
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {'status': 'running', 'device': 'cpu', 'optimizer_steps_added': 0,
              'cumulative_training_commits': 4000,
              'architecture': {'name': 'ConditionalGeometryBlockVAE', 'block_gaussians': 32,
                               'packed_features': 707, 'latent_channels': 512},
              'checkpoint_sha256': sha(checkpoint_path), 'decoder_sha256': sha(decoder_path),
              'source_sha256': {name: sha(Path(__file__).with_name(name))
                                for name in ('codec_model.py', 'codec_sampling.py', 'block_model.py', 'verify_codec.py')},
              'scope': 'CPU checkpoint/encoder/decoder/export compatibility; no new PSNR measurement',
              'scenes': {}}
    with tempfile.TemporaryDirectory(prefix='codec-export-', dir=out.parent) as temporary:
        export_decoder(model, Path(temporary))
        restored = load_decoder(Path(temporary) / 'decoder_only.pt').eval()
        assert all(torch.equal(value, restored.state_dict()[key]) for key, value in decoder.state_dict().items())
        for name in ('apartment', 'street'):
            packed_path, latent_path = run / 'cache' / f'{name}_target_packed.pt', run / name / 'z1.pt'
            packed = torch.load(packed_path, map_location='cpu', weights_only=True)
            latent = torch.load(latent_path, map_location='cpu', weights_only=True)
            assert packed.shape == (31250, 707) and latent['z'].shape == (31250, 512)
            ids = torch.linspace(0, len(packed) - 1, 256).long()
            values = packed[ids]
            z, kl, logvar = model.encode(values, sample=False)
            expected = model.decode_normalized(z)
            assert torch.equal(expected, decoder.decode_normalized(z))
            assert torch.equal(expected, restored.decode_normalized(z))
            gaussians = model.decode(z, latent['origin'], latent['extent'])
            recovered = restored.decode(z, latent['origin'], latent['extent'])
            assert all(torch.equal(value, recovered[key]) for key, value in gaussians.items())
            assert all(bool(torch.isfinite(value).all()) for value in gaussians.values())
            torch.manual_seed(20261021)
            sampled, sampled_kl, sampled_logvar = model.encode(values, sample=True)
            assert bool(torch.isfinite(sampled).all()) and bool((sampled != z).any())
            assert torch.equal(logvar, sampled_logvar) and torch.equal(kl, sampled_kl)
            result['scenes'][name] = {'checked_blocks': len(ids), 'decoded_gaussians': len(gaussians['means']),
                                      'packed_sha256': sha(packed_path), 'latent_sha256': sha(latent_path),
                                      'decoder_normalized_exact': True, 'export_load_exact': True,
                                      'world_gaussians_exact': True, 'posterior_sample_finite_and_nonzero': True,
                                      'CPU_mu_vs_saved_GPU_mu_max_abs': float((z - latent['z'][ids]).abs().max()),
                                      'KL': float(kl), 'posterior_std': float((.5 * logvar).exp().mean())}
    result['status'] = 'passed'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'device': 'cpu', 'output': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.run, args.out)
