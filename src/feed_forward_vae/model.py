"""16^3 fixed-address VAE; decoder receives only latent and spatial metadata."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def fourier(x):
    frequency = x.new_tensor([1, 2, 4, 8, 16, 32]) * (2 * math.pi)
    phase = x[..., None] * frequency
    return torch.cat([phase.sin(), phase.cos()], -1).flatten(-2)


def grid_coordinates(size, device):
    axis = torch.arange(size, device=device)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing='ij')
    return torch.stack([x, y, z], -1).reshape(-1, 3)


def warped_grid_edges(size, device):
    axis = torch.arange(size + 1, device=device).float() / size * 2 - 1
    return .5 + .5 * axis.sign() * axis.square()


def quaternion_matrix(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(-1, 3, 3)


@torch.no_grad()
def encode_features(gaussians, origin, extent, size=16, grid_power=1):
    assert grid_power in (1, 2)
    if grid_power == 1:
        cell_size = extent / size
        ijk = ((gaussians['means'] - origin) / cell_size).floor().long()
        assert ((ijk >= 0) & (ijk < size)).all(), 'Gaussian center outside shared AABB'
        local = (gaussians['means'] - origin) / cell_size - ijk
    else:
        edges = warped_grid_edges(size, origin.device)
        boundaries = origin + edges[:, None] * extent
        means = gaussians['means']
        assert ((means >= boundaries[0]) & (means < boundaries[-1])).all(), 'Gaussian center outside shared AABB'
        ijk = torch.stack([torch.bucketize(means[:, axis].contiguous(),
                          boundaries[1:-1, axis].contiguous(), right=True) for axis in range(3)], -1)
        cell_origin = origin + edges[ijk] * extent
        cell_size = (edges[ijk + 1] - edges[ijk]) * extent
        local = (means - cell_origin) / cell_size
    ids = ijk[:, 0] + size * ijk[:, 1] + size**2 * ijk[:, 2]
    rotation = quaternion_matrix(gaussians['quats'])
    transform = rotation * gaussians['scales'][:, None, :]
    if grid_power == 1:
        transform = transform / cell_size[None, :, None]
    else:
        transform = transform / cell_size[:, :, None]
    # QR avoids squaring the condition number of very flat trained Gaussians.
    # A.T=QR implies covariance=A A.T=R.T R; choose positive Cholesky diagonal.
    upper = torch.linalg.qr(transform.double().transpose(-1, -2), mode='r').R
    chol = upper.transpose(-1, -2)
    chol = (chol * chol.diagonal(dim1=-2, dim2=-1).sign()[:, None, :]).float()
    diag = chol.diagonal(dim1=-2, dim2=-1)
    off = torch.stack([chol[:, 1, 0] / diag[:, 1], chol[:, 2, 0] / diag[:, 2],
                       chol[:, 2, 1] / diag[:, 2]], -1)
    basic = torch.cat([local, diag.log(), off,
                       torch.logit(gaussians['opacities'].clamp(1e-6, 1-1e-6))[:, None],
                       gaussians['colors'].flatten(1)], -1)
    assert basic.shape[1] == 22 and torch.isfinite(basic).all()
    alpha = gaussians['opacities']
    occupancy = torch.bincount(ids, weights=alpha, minlength=size**3)
    target_p = occupancy / occupancy.sum().clamp_min(1e-12)
    if occupancy.sum() == 0:
        target_p.fill_(1 / size**3)
    return basic, ids, alpha, target_p


def allocate(logits, total, minimum=4):
    n = len(logits)
    assert total >= minimum * n
    p = logits.float().softmax(0)
    quota = p.double() * (total - minimum * n)
    counts = quota.floor().long() + minimum
    remainder = total - int(counts.sum())
    order = torch.argsort(quota - quota.floor(), descending=True, stable=True)
    counts[order[:remainder]] += 1
    assert int(counts.sum()) == total and int(counts.min()) >= minimum
    return counts, p


class ContextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depth = nn.Conv3d(width, width, 3, padding=1, groups=width)
        self.up = nn.Conv3d(width, width * 2, 1)
        self.down = nn.Conv3d(width * 2, width, 1)

    def forward(self, x):
        return x + self.down(F.silu(self.up(self.depth(x))))


class GaussianVAE(nn.Module):
    def __init__(self, size=16, channels=128, width=256, query_width=64, chunk=65536, fp32_decoder=False,
                 grid_power=1, anneal_position_anchor=False, min_per_cell=4, asinh_covariance_features=False,
                 fine_residual=False):
        super().__init__()
        assert type(min_per_cell) is int and min_per_cell > 0
        self.min_per_cell = min_per_cell
        assert grid_power in (1, 2)
        self.grid_power = grid_power
        self.anneal_position_anchor = anneal_position_anchor
        self.asinh_covariance_features = asinh_covariance_features
        self.fine_residual = fine_residual
        if anneal_position_anchor:
            self.register_buffer('position_anchor', torch.tensor(1., dtype=torch.float32))
        self.size, self.channels, self.chunk = size, channels, chunk
        self.query_width = query_width
        self.fp32_decoder = fp32_decoder
        self.point = nn.Sequential(nn.Linear(58, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.score, self.value = nn.Linear(64, 4), nn.Linear(64, 128)
        self.pool_project = nn.Linear(258, width)
        self.enc_context = nn.Sequential(*[ContextBlock(width) for _ in range(3)])
        self.posterior = nn.Conv3d(width, 2 * channels, 1)
        self.enc_position = nn.Linear(6, width)
        self.dec_position = nn.Linear(6, width)
        self.dec_project = nn.Conv3d(channels, width, 1)
        self.dec_context = nn.Sequential(*[ContextBlock(width) for _ in range(3)])
        self.allocation = nn.Linear(width, 1)
        self.film = nn.Linear(width, 4 * query_width)
        self.query1, self.query2 = nn.Linear(39, query_width), nn.Linear(query_width, query_width)
        self.output = nn.Linear(query_width, 23)
        self.register_buffer('feature_mean', torch.zeros(22))
        self.register_buffer('feature_std', torch.ones(22))
        self.register_buffer('cells', grid_coordinates(size, 'cpu').float())
        if grid_power == 2:
            edges = warped_grid_edges(size, 'cpu')
            self.register_buffer('cell_lower', edges[self.cells.long()], persistent=False)
            self.register_buffer('cell_width', edges[self.cells.long() + 1] - edges[self.cells.long()], persistent=False)
        self.register_buffer('sobol', torch.quasirandom.SobolEngine(3, scramble=True, seed=731)
                             .draw(1_000_000).clamp(1e-6, 1-1e-6), persistent=False)
        nn.init.normal_(self.posterior.weight, std=.01)
        nn.init.zeros_(self.posterior.bias)
        self.posterior.bias.data[channels:] = -6
        nn.init.normal_(self.output.weight, std=.001)
        nn.init.zeros_(self.output.bias)
        self.output.bias.data[3:6] = math.log(math.expm1(.01))
        self.output.bias.data[10] = math.log(.01 / .99)
        nn.init.normal_(self.film.weight, std=.01)
        nn.init.zeros_(self.film.bias)
        if self.asinh_covariance_features:
            self.register_buffer('cov_feature_mean', torch.zeros(3))
            self.register_buffer('cov_feature_std', torch.ones(3))
            self.cov_feature_projection = nn.Linear(3, 64, bias=False)
            nn.init.zeros_(self.cov_feature_projection.weight)
        if fine_residual:
            self.fine_size = 64
            edges = warped_grid_edges(64, 'cpu') if grid_power == 2 else torch.linspace(0, 1, 65)
            self.register_buffer('fine_edges', edges, persistent=False)
            # Adding modules must not consume the coarse/camera RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.fine_posterior = nn.Linear(66, 128)
                self.fine_query = nn.Linear(query_width + 64, 64)
                self.fine_output = nn.Linear(64, 23)
                nn.init.zeros_(self.fine_posterior.weight)
                nn.init.zeros_(self.fine_posterior.bias)
                self.fine_posterior.weight.data[:64, :64] = torch.eye(64)
                self.fine_posterior.bias.data[64:] = -6
                nn.init.zeros_(self.fine_output.weight)
                nn.init.zeros_(self.fine_output.bias)
            self.fine_rng = None
            self._fine_rng_state = None

    def get_fine_rng_state(self):
        return self.fine_rng.get_state() if self.fine_rng is not None else self._fine_rng_state

    def set_fine_rng_state(self, state):
        self.fine_rng = None
        self._fine_rng_state = state

    def fine_noise(self, mu):
        if self.fine_rng is None:
            self.fine_rng = torch.Generator(device=mu.device).manual_seed(20261017)
            if self._fine_rng_state is not None:
                self.fine_rng.set_state(self._fine_rng_state.cpu())
        return torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=self.fine_rng)

    @torch.no_grad()
    def fine_cell_ids(self, normalized):
        ijk = torch.stack([torch.bucketize(normalized[:, axis].contiguous(),
                          self.fine_edges[1:-1], right=True) for axis in range(3)], -1)
        return ijk[:, 0] + self.fine_size * ijk[:, 1] + self.fine_size**2 * ijk[:, 2]

    def position(self, extent):
        if self.grid_power == 2:
            return torch.cat([(self.cell_lower + .5 * self.cell_width) * 2 - 1,
                              (self.cell_width * extent).log()], -1)
        return torch.cat([(self.cells + .5) / self.size * 2 - 1,
                          (extent / self.size).log().expand(len(self.cells), -1)], -1)

    def to_grid(self, x):
        return x.T.reshape(1, -1, self.size, self.size, self.size)

    def pool_chunk(self, basic, ids, fine_ids=None):
        n = self.size**3
        normalized = (basic - self.feature_mean) / self.feature_std
        if self.asinh_covariance_features:
            covariance = (basic[:, 6:9].asinh() - self.cov_feature_mean) / self.cov_feature_std
            h = self.point[0](torch.cat([normalized, fourier(basic[:, :3])], -1)) + self.cov_feature_projection(covariance)
            h = self.point[3](self.point[2](self.point[1](h)))
        else:
            h = self.point(torch.cat([normalized, fourier(basic[:, :3])], -1))
        scores = (8 * torch.tanh(self.score(h).float() / 8)).exp()
        values = self.value(h).float().reshape(-1, 4, 32)
        numerator = values.new_zeros(n, 4, 32).index_add(0, ids, values * scores[..., None])
        denominator = scores.new_zeros(n, 4).index_add(0, ids, scores)
        hf = h.float()
        summed = hf.new_zeros(n, 64).index_add(0, ids, hf)
        maximum = hf.new_full((n, 64), -torch.inf).scatter_reduce(
            0, ids[:, None].expand(-1, 64), hf, reduce='amax', include_self=True)
        result = numerator, denominator, summed, maximum
        if fine_ids is not None:
            result += (hf.new_zeros(self.fine_size**3, 64).index_add(0, fine_ids, hf),)
        return result

    def encode(self, basic, ids, alpha, extent, sample=True):
        if self.fine_residual:
            normalized = ((self.cells[ids] + basic[:, :3]) / self.size if self.grid_power == 1 else
                          self.cell_lower[ids] + self.cell_width[ids] * basic[:, :3])
            fine_ids = self.fine_cell_ids(normalized)
        sums = None
        for start in range(0, len(basic), self.chunk):
            args = basic[start:start+self.chunk], ids[start:start+self.chunk]
            if self.fine_residual:
                args += (fine_ids[start:start+self.chunk],)
            part = checkpoint(self.pool_chunk, *args, use_reentrant=False) if self.training else self.pool_chunk(*args)
            if sums is None:
                sums = part
            else:
                merged = tuple(a + b for a, b in zip(sums[:3], part[:3])) + (torch.maximum(sums[3], part[3]),)
                sums = merged + (sums[4] + part[4],) if self.fine_residual else merged
        numerator, denominator, summed, maximum = sums[:4]
        count = torch.bincount(ids, minlength=self.size**3).float()
        mass = torch.bincount(ids, weights=alpha, minlength=self.size**3)
        pooled = torch.cat([(numerator / denominator.clamp_min(1e-12)[..., None]).flatten(1),
                            summed / count.clamp_min(1)[:, None],
                            torch.where(count[:, None] > 0, maximum, 0),
                            count.log1p()[:, None], mass.log1p()[:, None]], -1)
        x = self.pool_project(pooled) + self.enc_position(self.position(extent))
        mu, logvar = self.posterior(self.enc_context(self.to_grid(x))).float().chunk(2, 1)
        logvar = logvar.clamp(-12, 4)
        z = mu + (.5 * logvar).exp() * torch.randn_like(mu) if sample else mu
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        if self.fine_residual:
            count = torch.bincount(fine_ids, minlength=self.fine_size**3).float()
            mass = torch.bincount(fine_ids, weights=alpha, minlength=self.fine_size**3)
            pooled = torch.cat([sums[4] / count.clamp_min(1)[:, None],
                                count.log1p()[:, None], mass.log1p()[:, None]], -1)
            fine_mu, fine_logvar = self.fine_posterior(pooled).float().chunk(2, -1)
            fine_logvar = fine_logvar.clamp(-12, 4)
            fine = fine_mu + (.5 * fine_logvar).exp() * self.fine_noise(fine_mu) if sample else fine_mu
            fine = fine.T.reshape(1, 64, self.fine_size, self.fine_size, self.fine_size)
            fine_kl = .5 * (fine_mu.square() + fine_logvar.exp() - 1 - fine_logvar).mean()
            return (z, fine), mu, logvar, kl, fine_kl
        return z, mu, logvar, kl

    def query_chunk(self, query, cell_ids, film, origin, extent, fine=None):
        g1, b1, g2, b2 = film[cell_ids].chunk(4, -1)
        x = F.silu(self.query1(torch.cat([query, fourier(query)], -1)) * (1 + g1) + b1)
        x = F.silu(self.query2(x) * (1 + g2) + b2)
        raw = self.output(x).float()
        if fine is not None:
            anchor = self.position_anchor if self.anneal_position_anchor else 1
            provisional = torch.sigmoid(anchor * torch.logit(query) + raw[:, :3])
            normalized = ((self.cells[cell_ids] + provisional) / self.size if self.grid_power == 1 else
                          self.cell_lower[cell_ids] + self.cell_width[cell_ids] * provisional)
            selected = fine[self.fine_cell_ids(normalized.detach())]
            raw = raw + self.fine_output(F.silu(self.fine_query(torch.cat([x, selected], -1)))).float()
        if self.anneal_position_anchor:
            local = torch.sigmoid(self.position_anchor * torch.logit(query) + raw[:, :3])
        else:
            local = torch.sigmoid(torch.logit(query) + raw[:, :3])
        if self.grid_power == 1:
            cell_size = extent / self.size
            means = origin + cell_size * (self.cells[cell_ids] + local)
            scales = cell_size.prod().pow(1/3) * F.softplus(raw[:, 3:6]) + 1e-7
        else:
            cell_origin = origin + self.cell_lower[cell_ids] * extent
            cell_size = self.cell_width[cell_ids] * extent
            means = cell_origin + cell_size * local
            scales = cell_size.prod(-1, keepdim=True).pow(1/3) * F.softplus(raw[:, 3:6]) + 1e-7
        quat = raw[:, 6:10] + raw.new_tensor([1, 0, 0, 0])
        quat = F.normalize(quat, dim=-1)
        return torch.cat([means, scales, quat, raw[:, 10:11].sigmoid(), raw[:, 11:23]], -1)

    def decode(self, z, origin, extent, total=1_000_000):
        if self.fp32_decoder:
            with torch.autocast('cuda', enabled=False):
                z = tuple(value.float() for value in z) if self.fine_residual else z.float()
                return self._decode(z, origin.float(), extent.float(), total)
        return self._decode(z, origin, extent, total)

    def _decode(self, z, origin, extent, total):
        fine = None
        if self.fine_residual:
            z, fine = z
            assert tuple(fine.shape) == (1, 64, self.fine_size, self.fine_size, self.fine_size)
            fine = fine.flatten(2)[0].T
        x = self.dec_project(z) + self.to_grid(self.dec_position(self.position(extent)))
        x = self.dec_context(x).flatten(2)[0].T
        logits = self.allocation(x).float().flatten()
        counts, p = allocate(logits.detach(), total, minimum=self.min_per_cell)
        cell_ids = torch.repeat_interleave(torch.arange(len(counts), device=z.device), counts,
                                          output_size=total)
        starts = counts.cumsum(0) - counts
        local_ids = torch.arange(total, device=z.device) - starts[cell_ids]
        film = self.film(x)
        outputs = []
        for start in range(0, total, self.chunk):
            args = (self.sobol[local_ids[start:start+self.chunk]], cell_ids[start:start+self.chunk],
                    film, origin, extent)
            if self.fine_residual:
                args += (fine,)
            output = checkpoint(self.query_chunk, *args, use_reentrant=False) if self.training else self.query_chunk(*args)
            outputs.append(output)
        values = torch.cat(outputs)
        gaussians = {'means': values[:, :3], 'scales': values[:, 3:6], 'quats': values[:, 6:10],
                     'opacities': values[:, 10], 'colors': values[:, 11:].reshape(-1, 4, 3)}
        return gaussians, logits, counts

    def forward(self, basic, ids, alpha, origin, extent, total, sample=True):
        encoded = self.encode(basic, ids, alpha, extent, sample)
        z, mu, logvar, kl = encoded[:4]
        gaussians, logits, counts = self.decode(z, origin, extent, total)
        aux = {'logits': logits, 'counts': counts, 'kl': kl, 'mu': mu, 'logvar': logvar}
        if self.fine_residual:
            aux['fine_kl'] = encoded[4]
        return gaussians, aux
