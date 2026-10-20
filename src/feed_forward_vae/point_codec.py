"""Spatially ordered Gaussian VAE with a shared appearance basis.

Geometry is initialized near losslessly inside the sampled latent. There are no
Gaussian banks, scene IDs, encoder skips, count tables, or per-scene decoder weights.
64 neighboring Gaussian codes form one spatial token;1M inputs give15625 tokens.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def pack(g, origin, extent):
    q = F.normalize(g['quats'], dim=-1)
    q = q * torch.where(q[:, :1] < 0, -1., 1.)
    length = q[:, 1:].norm(dim=-1, keepdim=True)
    angle = 2*torch.atan2(length, q[:, :1])
    rotation = q[:, 1:] * torch.where(length > 1e-8, angle/length.clamp_min(1e-8), 2.)
    value = torch.cat([(g['means']-origin)/extent, g['scales'].log(), rotation,
                       g['opacities'][:, None], g['colors'].flatten(1)], -1)
    xyz = (value[:, :3].clamp(0, 1-1e-7)*1024).long()
    morton = torch.zeros(len(value), device=value.device, dtype=torch.long)
    for bit in range(10):
        for axis in range(3):
            morton |= ((xyz[:, axis] >> bit) & 1) << (3*bit+axis)
    return value[torch.argsort(morton, stable=True)]


def unpack(value, origin, extent):
    angle = value[:, 6:9].norm(dim=-1, keepdim=True)
    factor = torch.where(angle > 1e-8, torch.sin(angle/2)/angle.clamp_min(1e-8), .5)
    return dict(means=origin+extent*value[:, :3], scales=value[:, 3:6].exp(),
                quats=torch.cat([torch.cos(angle/2), value[:, 6:9]*factor], -1),
                opacities=value[:, 9].clamp(0, 1), colors=value[:, 10:].reshape(-1, 4, 3))


class SpatialPointVAE(nn.Module):
    group = 64

    def __init__(self, mean, scale, basis, component_scale, width=128, chunk=65536):
        super().__init__()
        mean, scale, basis, component_scale = [v.float() for v in (mean, scale, basis, component_scale)]
        self.channels = 10+basis.shape[1]
        self.width, self.chunk = width, chunk
        self.register_buffer('feature_mean', mean.clone())
        self.register_buffer('feature_scale', scale.clone())
        self.register_buffer('basis', basis.clone())
        self.register_buffer('component_scale', component_scale.clone())
        self.register_buffer('latent_gain', mean.new_tensor([1e-4]*10+[1.]*basis.shape[1]))
        self.register_buffer('output_gain', scale*scale.new_tensor([1e-4]*10+[1.]*12))
        self.encoder = nn.Sequential(nn.Linear(22, width), nn.SiLU(), nn.Linear(width, self.channels))
        self.decoder = nn.Sequential(nn.Linear(self.channels, width), nn.SiLU(), nn.Linear(width, 22))
        for module in (self.encoder[-1], self.decoder[-1]):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
        self.logvar = nn.Parameter(torch.tensor([-32.]*10+[-12.]*basis.shape[1]))

    def posterior(self, value, sampled):
        normalized = (value-self.feature_mean)/self.feature_scale
        appearance = ((value[:, 10:]-self.feature_mean[10:])@self.basis)/self.component_scale
        mu = torch.cat([normalized[:, :10], appearance], -1)
        mu = mu+self.encoder(normalized)*self.latent_gain
        logvar = self.logvar.clamp(-40, 2)
        z = mu+torch.randn_like(mu)*(.5*logvar).exp() if sampled else mu
        kl = .5*(mu.square()+logvar.exp()-1-logvar).mean()
        return z, kl

    def reconstruct(self, z):
        geometry = z[:, :10]*self.feature_scale[:10]+self.feature_mean[:10]
        appearance = (z[:, 10:]*self.component_scale)@self.basis.T+self.feature_mean[10:]
        return torch.cat([geometry, appearance], -1)+self.decoder(z)*self.output_gain

    def forward_chunk(self, value, sampled):
        z, kl = self.posterior(value, sampled)
        return self.reconstruct(z), kl

    def forward(self, value, sampled=True):
        values, kl = [], value.new_zeros(())
        for part in value.split(self.chunk):
            decoded, term = (checkpoint(self.forward_chunk, part, sampled, use_reentrant=False)
                             if self.training else self.forward_chunk(part, sampled))
            values.append(decoded)
            kl = kl+term*(len(part)/len(value))
        return torch.cat(values), kl

    def encode(self, value, sampled=False):
        assert len(value) % self.group == 0
        z = torch.cat([self.posterior(part, sampled)[0] for part in value.split(self.chunk)])
        return z.reshape(-1, self.group*self.channels)

    def decode(self, z, origin, extent, total):
        assert z.shape == (total//self.group, self.group*self.channels)
        values = torch.cat([self.reconstruct(part) for part in z.reshape(total, self.channels).split(self.chunk)])
        return unpack(values, origin, extent)

    @classmethod
    def from_state(cls, state, config):
        model = cls(state['feature_mean'], state['feature_scale'], state['basis'],
                    state['component_scale'], config['width'], config['chunk'])
        model.load_state_dict(state)
        return model
