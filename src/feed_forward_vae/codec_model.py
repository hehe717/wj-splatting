"""Conditional geometry joint512 VAE; candidate26 sampling and objective."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src/feed_forward_vae'))
import torch
from torch import nn
from block_model import unpack_values


def sample_batch(packed, mean, std, step, batch=8192):
    """Source order: apartment, street, fresh random; no auxiliary forward."""
    assert 1 <= step <= 3000 and batch % 4 == 0
    if step <= 100:
        normalized = .5*torch.randn(batch, 707, device=mean.device)
        return normalized*std+mean, normalized, {'random': slice(0, batch)}
    quarter = batch//4
    daz = torch.cat([v[torch.randint(len(v), (quarter,), device=v.device)] for v in packed])
    random = .5*torch.randn(batch//2, 707, device=mean.device)
    values = torch.cat([daz, random*std+mean])
    normalized = torch.cat([(daz-mean)/std, random])
    return values, normalized, {'apartment': slice(0, quarter), 'street': slice(quarter, 2*quarter),
                                'daz': slice(0, 2*quarter), 'random': slice(2*quarter, batch)}


def loss_weights(std):
    weights = torch.ones_like(std)
    weights[:3] = 10000
    points = weights[3:].reshape(32, 22)
    points[:, :10] = 100
    variance = std[3:].reshape(32, 22)[:, 10:].square()
    points[:, 10:] = variance/variance.mean()
    return weights


def sampled_forward(model, values):
    # One encoder pass. Retain its mu to split KL by source, then sample exactly once.
    mu, _, logvar = model.encode(values, sample=False)
    z = mu+(.5*logvar).exp()*torch.randn_like(mu)
    kl_rows = .5*(mu.square()+logvar.exp()-1-logvar).mean(-1)
    return z, model.decode_normalized(z), kl_rows, logvar


def source_metrics(components, kl_rows, weights, logvar, sources):
    result = {}
    for name, selected in sources.items():
        error = components.detach()[selected]
        points = error[:, 3:].reshape(-1, 32, 22)
        reconstruction = float((error*weights).mean(dtype=torch.float64))
        kl = float(kl_rows.detach()[selected].mean(dtype=torch.float64))
        result[name] = {'blocks': len(error), 'R': reconstruction, 'K': kl, 'loss': reconstruction+1e-5*kl,
            'center_mse_normalized': float(error[:, :3].mean()),
            'xyz_mse_normalized': float(points[..., :3].mean()),
            'logcov_mse_normalized': float(points[..., 3:9].mean()),
            'opacity_mse_normalized': float(points[..., 9:10].mean()),
            'SH_mse_normalized': float(points[..., 10:].mean()),
            'posterior_std': float((.5*logvar.detach()[selected]).exp().mean())}
    return result


class DecoderOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder_center = nn.Linear(4, 3)
        self.decoder_geometry = nn.Linear(320, 320)
        self.decoder_sh = nn.Linear(508, 384)
        self.decoder_sh_residual = nn.Sequential(nn.Linear(508, 512), nn.SiLU(), nn.Linear(512, 384))
        self.register_buffer('feature_mean', torch.zeros(707))
        self.register_buffer('feature_std', torch.ones(707))

    def decode_normalized(self, z):
        geometry = self.decoder_geometry(z[:, 4:324]).reshape(-1, 32, 10)
        sh = (self.decoder_sh(z[:, 4:])+self.decoder_sh_residual(z[:, 4:])).reshape(-1, 32, 12)
        return torch.cat([self.decoder_center(z[:, :4]), torch.cat([geometry, sh], -1).flatten(1)], -1)

    def decode(self, z, origin, extent):
        return unpack_values(self.decode_normalized(z)*self.feature_std+self.feature_mean, origin, extent)


class ConditionalGeometryBlockVAE(DecoderOnly):
    def __init__(self, block=32, latent=512, width=512):
        assert (block, latent, width) == (32, 512, 512)
        super().__init__()
        self.block, self.latent = block, latent
        self.encoder_center = nn.Linear(3, 4)
        self.encoder_geometry = nn.Linear(320, 320)
        self.encoder_sh = nn.Linear(704, 188)
        self.encoder_sh_residual = nn.Sequential(nn.Linear(704, 512), nn.SiLU(), nn.Linear(512, 188))
        self.log_variance = nn.Parameter(torch.full((512,), -18.))
        for layer in (self.encoder_sh_residual[-1], self.decoder_sh_residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(self, values, sample=True):
        x = (values-self.feature_mean)/self.feature_std
        points = x[:, 3:]
        geometry = points.reshape(-1, 32, 22)[..., :10].flatten(1)
        mu = torch.cat([self.encoder_center(x[:, :3]), self.encoder_geometry(geometry),
                        self.encoder_sh(points)+self.encoder_sh_residual(points)], -1)
        logvar = self.log_variance.clamp(-28, 4).expand_as(mu)
        z = mu+(.5*logvar).exp()*torch.randn_like(mu) if sample else mu
        kl = .5*(mu.square()+logvar.exp()-1-logvar).mean()
        return z, kl, logvar


def export_decoder(model, out):
    state = model.state_dict()
    decoder = {k: v.detach().cpu() for k, v in state.items() if k.startswith('decoder_')}
    norm = {k: state[k].detach().cpu() for k in ('feature_mean', 'feature_std')}
    path = out/'decoder_only.pt'
    torch.save({'architecture': {'name': 'ConditionalGeometryBlockVAE', 'block': 32, 'latent': 512, 'geometry': 320, 'sh': 188, 'width': 512},
                'decoder': decoder, 'normalization': norm}, path)
    return {'decoder_tensor_bytes': sum(v.numel()*v.element_size() for v in decoder.values()),
            'normalization_tensor_bytes': sum(v.numel()*v.element_size() for v in norm.values()),
            'decoder_file_bytes': path.stat().st_size}


def load_decoder(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert set(saved) == {'architecture', 'decoder', 'normalization'}
    assert saved['architecture'] == {'name': 'ConditionalGeometryBlockVAE', 'block': 32, 'latent': 512, 'geometry': 320, 'sh': 188, 'width': 512}
    assert all(k.startswith('decoder_') for k in saved['decoder'])
    assert set(saved['normalization']) == {'feature_mean', 'feature_std'}
    decoder = DecoderOnly()
    decoder.load_state_dict({**saved['decoder'], **saved['normalization']}, strict=True)
    return decoder
