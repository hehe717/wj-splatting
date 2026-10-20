"""Shared learned block VAE. Every Gaussian attribute crosses the sampled latent."""
import torch
from torch import nn
from model import quaternion_matrix


def morton_order(position):
    xyz = (position.clamp(0, 1-1e-7) * (1 << 20)).long()
    code = torch.zeros(len(xyz), dtype=torch.long, device=position.device)
    for bit in range(20):
        for axis in range(3):
            code |= ((xyz[:, axis] >> bit) & 1) << (3*bit+axis)
    return torch.argsort(code, stable=True)


@torch.no_grad()
def pack_scene(scene, block=32):
    g = scene.gaussians
    position = (g['means'] - scene.origin) / scene.extent
    order = morton_order(position)
    xyz = position[order].reshape(-1, block, 3)
    center = xyz.mean(1)
    rotation = quaternion_matrix(g['quats']).double()
    # Log covariance removes quaternion sign/axis ambiguity; no learned information bypass.
    log_variance = 2 * (g['scales'].double() / scene.extent.prod().pow(1/3)).log()
    log_cov = (rotation * log_variance[:, None]) @ rotation.transpose(-1, -2)
    six = log_cov[:, [0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]].float()
    values = torch.cat([xyz-center[:, None], six[order].reshape(-1, block, 6),
        torch.logit(g['opacities'][order].clamp(1e-6, 1-1e-6)).reshape(-1, block, 1),
        g['colors'][order].reshape(-1, block, 12)], -1)
    return torch.cat([center, values.flatten(1)], -1), order


def unpack_values(values, origin, extent, block=32):
    center, points = values[:, :3], values[:, 3:].reshape(-1, block, 22)
    means = origin + (center[:, None]+points[..., :3]).reshape(-1, 3) * extent
    six = points[..., 3:9].reshape(-1, 6)
    a, b, c, d, e, f = six.unbind(-1)
    matrix = torch.stack([a, d, e, d, b, f, e, f, c], -1).reshape(-1, 3, 3)
    eigen, rotation = torch.linalg.eigh(matrix)
    variance = eigen.clamp(-40, 2).exp() * extent.prod().pow(2/3)
    covariance = (rotation * variance[:, None]) @ rotation.transpose(-1, -2)
    return {'means': means, 'covars': covariance,
            'opacities': points[..., 9].reshape(-1).sigmoid(),
            'colors': points[..., 10:].reshape(-1, 4, 3)}


class BlockVAE(nn.Module):
    def __init__(self, block=32, latent=384, width=512):
        super().__init__()
        self.block, self.latent = block, latent
        dim = 3 + block*22
        self.encoder_mean = nn.Linear(dim, latent)
        self.encoder_residual = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, latent))
        self.encoder_logvar = nn.Linear(dim, latent)
        self.decoder_linear = nn.Linear(latent, dim)
        self.decoder_residual = nn.Sequential(nn.Linear(latent, width), nn.SiLU(), nn.Linear(width, dim))
        for layer in (self.encoder_residual[-1], self.decoder_residual[-1], self.encoder_logvar):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.encoder_logvar.bias, -18)
        self.register_buffer('feature_mean', torch.zeros(dim))
        self.register_buffer('feature_std', torch.ones(dim))

    def encode(self, values, sample=True):
        x = (values-self.feature_mean)/self.feature_std
        mu = self.encoder_mean(x) + self.encoder_residual(x)
        logvar = self.encoder_logvar(x).clamp(-28, 4)
        z = mu + (.5*logvar).exp()*torch.randn_like(mu) if sample else mu
        kl = .5 * (mu.square()+logvar.exp()-1-logvar).mean()
        return z, kl, logvar

    def decode_normalized(self, z):
        return self.decoder_linear(z) + self.decoder_residual(z)

    def decode(self, z, origin, extent):
        values = self.decode_normalized(z)*self.feature_std+self.feature_mean
        return unpack_values(values, origin, extent, self.block)


class CenteredBlockVAE(nn.Module):
    """Separate learned center posterior prevents attribute outliers corrupting its gradient."""
    def __init__(self, block=32, latent=384):
        super().__init__()
        self.block, self.latent = block, latent
        self.encoder_center = nn.Linear(3, 4)
        self.encoder_points = nn.Linear(block*22, latent-4)
        self.decoder_center = nn.Linear(4, 3)
        self.decoder_points = nn.Linear(latent-4, block*22)
        self.log_variance = nn.Parameter(torch.full((latent,), -18.))
        self.register_buffer('feature_mean', torch.zeros(3+block*22))
        self.register_buffer('feature_std', torch.ones(3+block*22))

    def encode(self, values, sample=True):
        x = (values-self.feature_mean)/self.feature_std
        mu = torch.cat([self.encoder_center(x[:, :3]), self.encoder_points(x[:, 3:])], -1)
        logvar = self.log_variance.clamp(-28, 4).expand_as(mu)
        z = mu + (.5*logvar).exp()*torch.randn_like(mu) if sample else mu
        kl = .5*(mu.square()+logvar.exp()-1-logvar).mean()
        return z, kl, logvar

    def decode_normalized(self, z):
        return torch.cat([self.decoder_center(z[:, :4]), self.decoder_points(z[:, 4:])], -1)

    def decode(self, z, origin, extent):
        values = self.decode_normalized(z)*self.feature_std+self.feature_mean
        return unpack_values(values, origin, extent, self.block)


class NonlinearCenteredBlockVAE(CenteredBlockVAE):
    """Joint point residuals with the unchanged learned center bottleneck."""
    def __init__(self, block=32, latent=256, width=512):
        super().__init__(block, latent)
        self.encoder_points_residual = nn.Sequential(
            nn.Linear(block*22, width), nn.SiLU(), nn.Linear(width, latent-4))
        self.decoder_points_residual = nn.Sequential(
            nn.Linear(latent-4, width), nn.SiLU(), nn.Linear(width, block*22))
        for layer in (self.encoder_points_residual[-1], self.decoder_points_residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode(self, values, sample=True):
        x = (values-self.feature_mean)/self.feature_std
        points = self.encoder_points(x[:, 3:]) + self.encoder_points_residual(x[:, 3:])
        mu = torch.cat([self.encoder_center(x[:, :3]), points], -1)
        logvar = self.log_variance.clamp(-28, 4).expand_as(mu)
        z = mu + (.5*logvar).exp()*torch.randn_like(mu) if sample else mu
        kl = .5*(mu.square()+logvar.exp()-1-logvar).mean()
        return z, kl, logvar

    def decode_normalized(self, z):
        points = self.decoder_points(z[:, 4:]) + self.decoder_points_residual(z[:, 4:])
        return torch.cat([self.decoder_center(z[:, :4]), points], -1)


class PointBlockVAE(nn.Module):
    """Capacity control: shared stochastic22->19 VAE,32 learned codes per block.

    No geometry identity path: every output is a learned affine map of z.
    This intentionally compresses less than the pooled/block baselines.
    """
    def __init__(self, block=32, point_latent=19):
        super().__init__()
        self.block, self.latent = block, block*point_latent
        self.point_latent = point_latent
        self.encoder = nn.Linear(22, point_latent)
        self.decoder = nn.Linear(point_latent, 22)
        self.log_variance = nn.Parameter(torch.full((point_latent,), -18.))
        self.register_buffer('point_mean', torch.zeros(22))
        self.register_buffer('point_std', torch.ones(22))
        self.register_buffer('feature_mean', torch.zeros(3+block*22))
        self.register_buffer('feature_std', torch.ones(3+block*22))

    def point_values(self, values):
        points = values[:, 3:].reshape(-1, self.block, 22)
        return torch.cat([points[..., :3]+values[:, None, :3], points[..., 3:]], -1)

    def encode(self, values, sample=True):
        x = (self.point_values(values)-self.point_mean)/self.point_std
        mu = self.encoder(x)
        logvar = self.log_variance.clamp(-28, 4).expand_as(mu)
        z = mu + (.5*logvar).exp()*torch.randn_like(mu) if sample else mu
        kl = .5*(mu.square()+logvar.exp()-1-logvar).mean()
        return z.flatten(1), kl, logvar

    def decode_normalized(self, z):
        points = self.decoder(z.reshape(-1, self.block, self.point_latent))*self.point_std+self.point_mean
        center = points[..., :3].mean(1)
        points = torch.cat([points[..., :3]-center[:, None], points[..., 3:]], -1)
        values = torch.cat([center, points.flatten(1)], -1)
        return (values-self.feature_mean)/self.feature_std

    def decode(self, z, origin, extent):
        values = self.decode_normalized(z)*self.feature_std+self.feature_mean
        return unpack_values(values, origin, extent, self.block)
