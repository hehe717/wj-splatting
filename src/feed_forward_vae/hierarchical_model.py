"""Learn fine spatial features before reducing them to a fixed scene VAE bottleneck."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model import ContextBlock, allocate, fourier, grid_coordinates, warped_grid_edges


def pack_fine(x):
    batch, channels, depth, height, width = x.shape
    return x.reshape(batch, channels, depth//2, 2, height//2, 2, width//2, 2).permute(
        0, 1, 3, 5, 7, 2, 4, 6).reshape(batch, channels*8, depth//2, height//2, width//2)


def unpack_fine(x):
    batch, channels, depth, height, width = x.shape
    return x.reshape(batch, channels//8, 2, 2, 2, depth, height, width).permute(
        0, 1, 5, 2, 6, 3, 7, 4).reshape(batch, channels//8, depth*2, height*2, width*2)


class HierarchicalGaussianVAE(nn.Module):
    """Fine-grid encoder -> 4x spatial reduction -> latent -> learned upsampling.

    No encoder skip, PCA basis, per-scene parameter, or Gaussian attribute copy
    reaches the decoder. All decoder point attributes are neural predictions.
    Grid/Sobol coordinates are fixed scene-independent query coordinates.
    """

    def __init__(self, size=128, channels=128, width=32, query_width=128,
                 chunk=65536, fp32_decoder=True, grid_power=2,
                 anneal_position_anchor=False, min_per_cell=0,
                 asinh_covariance_features=False, fine_residual=False, packed_fine_path=False, extra_fine_channels=0,
                 query_residual_width=0):
        super().__init__()
        assert size >= 8 and size % 4 == 0
        assert grid_power in (1, 2) and min_per_cell == 0
        assert not asinh_covariance_features and not fine_residual
        self.size, self.channels, self.width, self.chunk = size, channels, width, chunk
        self.latent_size, self.grid_power = size // 4, grid_power
        self.query_width, self.min_per_cell = query_width, 0
        self.fp32_decoder, self.anneal_position_anchor = fp32_decoder, anneal_position_anchor
        if anneal_position_anchor:
            self.register_buffer('position_anchor', torch.tensor(1., dtype=torch.float32))
        self.asinh_covariance_features, self.fine_residual = False, False
        self.packed_fine_path = packed_fine_path
        self.extra_fine_channels = extra_fine_channels
        self.latent_channels = channels + 8 * extra_fine_channels
        self.query_residual_width = query_residual_width
        self.point = nn.Sequential(nn.Linear(58, 64), nn.SiLU(), nn.Linear(64, width), nn.SiLU())
        self.pool_project = nn.Linear(width + 2, width)
        self.enc_position = nn.Linear(6, width)
        self.enc_fine = ContextBlock(width)
        self.enc_down1 = nn.Conv3d(width, width * 2, 2, stride=2)
        self.enc_mid = ContextBlock(width * 2)
        self.enc_down2 = nn.Conv3d(width * 2, width * 4, 2, stride=2)
        self.enc_coarse = nn.Sequential(ContextBlock(width * 4), ContextBlock(width * 4))
        self.posterior = nn.Conv3d(width * 4, channels * 2, 1)
        self.dec_project = nn.Conv3d(channels, width * 4, 1)
        self.dec_coarse = nn.Sequential(ContextBlock(width * 4), ContextBlock(width * 4))
        self.dec_up1 = nn.ConvTranspose3d(width * 4, width * 2, 2, stride=2)
        self.dec_mid = ContextBlock(width * 2)
        self.dec_up2 = nn.ConvTranspose3d(width * 2, width, 2, stride=2)
        self.dec_fine = ContextBlock(width)
        self.dec_position = nn.Linear(6, width)
        self.allocation = nn.Linear(width, 1)
        self.query1 = nn.Linear(width + 39, query_width)
        self.query2 = nn.Linear(query_width, query_width)
        self.output = nn.Linear(query_width, 23)
        self.register_buffer('feature_mean', torch.zeros(22))
        self.register_buffer('feature_std', torch.ones(22))
        self.register_buffer('cells', grid_coordinates(size, 'cpu').float(), persistent=False)
        edges = warped_grid_edges(size, 'cpu') if grid_power == 2 else torch.linspace(0, 1, size + 1)
        self.register_buffer('cell_lower', edges[self.cells.long()], persistent=False)
        self.register_buffer('cell_width', edges[self.cells.long() + 1] - edges[self.cells.long()], persistent=False)
        self.register_buffer('sobol', torch.quasirandom.SobolEngine(3, scramble=True, seed=731)
                             .draw(1_000_000).clamp(1e-6, 1-1e-6), persistent=False)
        nn.init.normal_(self.posterior.weight, std=.01)
        nn.init.zeros_(self.posterior.bias)
        self.posterior.bias.data[channels:] = -6
        nn.init.normal_(self.output.weight, std=.001)
        nn.init.zeros_(self.output.bias)
        self.output.bias.data[3:6] = math.log(math.expm1(.05))
        self.output.bias.data[10] = math.log(.05 / .95)
        if packed_fine_path:
            assert channels == 128
            # Learned fine posterior residuals occupy existing latent channels.
            # Both decoder paths consume the same sampled z; latent size is unchanged.
            self.enc_packed = nn.Conv3d(width * 2, 16, 1)
            self.dec_packed = nn.Conv3d(8, width * 2, 1)
            for layer in (self.enc_packed, self.dec_packed):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        if extra_fine_channels:
            self.enc_extra = nn.Conv3d(width * 2, extra_fine_channels * 2, 1)
            self.dec_extra = nn.Conv3d(extra_fine_channels, width * 2, 1)
            nn.init.normal_(self.enc_extra.weight, std=.01)
            nn.init.zeros_(self.enc_extra.bias)
            self.enc_extra.bias.data[extra_fine_channels:] = -6
            nn.init.zeros_(self.dec_extra.weight)
            nn.init.zeros_(self.dec_extra.bias)
        if query_residual_width:
            self.query_residual = nn.Sequential(nn.Linear(width + 39, query_residual_width), nn.SiLU(),
                nn.Linear(query_residual_width, query_residual_width), nn.SiLU(), nn.Linear(query_residual_width, 23))
            nn.init.zeros_(self.query_residual[-1].weight)
            nn.init.zeros_(self.query_residual[-1].bias)

    def position(self, extent):
        return torch.cat([(self.cell_lower + .5 * self.cell_width) * 2 - 1,
                          (self.cell_width * extent).log()], -1)

    def block(self, module, x):
        return checkpoint(module, x, use_reentrant=False) if self.training else module(x)

    def point_chunk(self, basic):
        normalized = (basic - self.feature_mean) / self.feature_std
        return self.point(torch.cat([normalized, fourier(basic[:, :3])], -1))

    def encode(self, basic, ids, alpha, extent, sample=True):
        features = torch.cat([self.block(self.point_chunk, part) for part in basic.split(self.chunk)]).float()
        count = torch.bincount(ids, minlength=self.size**3).float()
        mass = torch.bincount(ids, weights=alpha, minlength=self.size**3)
        pooled = features.new_zeros(self.size**3, self.width).index_add(0, ids, features)
        pooled = torch.cat([pooled / count.clamp_min(1)[:, None],
                            count.log1p()[:, None], mass.log1p()[:, None]], -1)
        x = self.pool_project(pooled) + self.enc_position(self.position(extent))
        x = x.T.reshape(1, self.width, self.size, self.size, self.size)
        x = self.block(self.enc_fine, x)
        x = self.block(self.enc_down1, x)
        x = self.block(self.enc_mid, x)
        if self.packed_fine_path:
            fine_mu, fine_logvar = self.block(self.enc_packed, x).float().chunk(2, 1)
        if self.extra_fine_channels:
            extra_mu, extra_logvar = self.block(self.enc_extra, x).float().chunk(2, 1)
        x = self.block(self.enc_down2, x)
        x = self.block(self.enc_coarse, x)
        mu, logvar = self.posterior(x).float().chunk(2, 1)
        if self.packed_fine_path:
            mu = torch.cat([mu[:, :64], mu[:, 64:] + pack_fine(fine_mu)], 1)
            logvar = torch.cat([logvar[:, :64], logvar[:, 64:] + pack_fine(fine_logvar)], 1)
        if self.extra_fine_channels:
            mu = torch.cat([mu, pack_fine(extra_mu)], 1)
            logvar = torch.cat([logvar, pack_fine(extra_logvar)], 1)
        logvar = logvar.clamp(-12, 4)
        z = mu + (.5 * logvar).exp() * torch.randn_like(mu) if sample else mu
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        return z, mu, logvar, kl

    def query_chunk(self, query, ids, features, origin, extent):
        inputs = torch.cat([features[ids], query, fourier(query)], -1)
        x = F.silu(self.query1(inputs))
        x = F.silu(self.query2(x))
        raw = self.output(x).float()
        if self.query_residual_width:
            raw = raw + self.query_residual(inputs).float()
        anchor = self.position_anchor if self.anneal_position_anchor else 1.
        local = torch.sigmoid(anchor * torch.logit(query) + raw[:, :3])
        cell_size = self.cell_width[ids] * extent
        means = origin + self.cell_lower[ids] * extent + cell_size * local
        scales = cell_size.prod(-1, keepdim=True).pow(1/3) * F.softplus(raw[:, 3:6]) + 1e-7
        quats = F.normalize(raw[:, 6:10] + raw.new_tensor([1, 0, 0, 0]), dim=-1)
        return torch.cat([means, scales, quats, raw[:, 10:11].sigmoid(), raw[:, 11:23]], -1)

    def decode(self, z, origin, extent, total=1_000_000):
        expected = (1, self.latent_channels, self.latent_size, self.latent_size, self.latent_size)
        assert tuple(z.shape) == expected
        x = self.block(self.dec_coarse, self.dec_project(z[:, :self.channels]))
        x = self.block(self.dec_up1, x)
        if self.packed_fine_path:
            x = x + self.block(self.dec_packed, unpack_fine(z[:, 64:self.channels]))
        if self.extra_fine_channels:
            x = x + self.block(self.dec_extra, unpack_fine(z[:, self.channels:]))
        x = self.block(self.dec_mid, x)
        x = self.block(self.dec_fine, self.block(self.dec_up2, x))
        features = x.flatten(2)[0].T + self.dec_position(self.position(extent))
        logits = self.allocation(features).float().flatten()
        counts, _ = allocate(logits.detach(), total, minimum=0)
        ids = torch.repeat_interleave(torch.arange(len(counts), device=z.device), counts, output_size=total)
        local_ids = torch.arange(total, device=z.device) - (counts.cumsum(0) - counts)[ids]
        values = []
        # Keep physical Gaussian output computation in FP32, as in the stable baseline.
        with torch.autocast(device_type=z.device.type, enabled=False):
            features = features.float()
            for start in range(0, total, self.chunk):
                args = (self.sobol[local_ids[start:start+self.chunk]], ids[start:start+self.chunk],
                        features, origin, extent)
                values.append(checkpoint(self.query_chunk, *args, use_reentrant=False)
                              if self.training else self.query_chunk(*args))
        values = torch.cat(values)
        return {'means': values[:, :3], 'scales': values[:, 3:6], 'quats': values[:, 6:10],
                'opacities': values[:, 10], 'colors': values[:, 11:].reshape(-1, 4, 3)}, logits, counts

    def forward(self, basic, ids, alpha, origin, extent, total, sample=True):
        z, mu, logvar, kl = self.encode(basic, ids, alpha, extent, sample)
        gaussians, logits, counts = self.decode(z, origin, extent, total)
        return gaussians, {'logits': logits, 'counts': counts, 'kl': kl, 'mu': mu, 'logvar': logvar}
