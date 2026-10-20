"""Full within-cell Gaussian-set supervision; targets are never decoder inputs."""
import math

import torch

from model import quaternion_matrix


def morton_key(local, ids):
    xyz = (local.detach().clamp(0, 1) * 1023).round().long()
    code = torch.zeros_like(ids)
    for bit in range(10):
        for axis in range(3):
            code |= ((xyz[:, axis] >> bit) & 1) << (3 * bit + axis)
    return (ids.long() << 30) | code


def log_covariance(gaussians):
    rotation = quaternion_matrix(gaussians['quats'].float())
    eigenvalues = 2 * gaussians['scales'].float().clamp_min(1e-12).log()
    return (rotation * eigenvalues[:, None]) @ rotation.transpose(-1, -2)


class GaussianSetTargets:
    """Match spatially sorted sets using rank quantiles in each predicted cell.

    Equal cell counts give a bijection; unequal counts resample the teacher set.
    Sorting indices are detached. Morton ordering is an approximate spatial
    correspondence, not optimal transport. No original attribute is copied to z.
    """

    def __init__(self, scene, model):
        self.origin, self.extent = scene.origin, scene.extent
        self.lower, self.width = model.cell_lower, model.cell_width
        valid = (scene.gaussians['opacities'] > 0).nonzero().flatten()
        ids = scene.ids[valid]
        local = ((scene.gaussians['means'][valid] - self.origin) / self.extent - self.lower[ids]) / self.width[ids]
        order = morton_key(local, ids).argsort(stable=True)
        self.target = {k: v[valid[order]].detach().float() for k, v in scene.gaussians.items()}
        self.local = local[order].detach()
        self.log_cov = log_covariance(self.target).detach()
        self.counts = torch.bincount(ids, minlength=model.size**3)
        self.starts = self.counts.cumsum(0) - self.counts

    def loss(self, output, counts):
        total = len(output['means'])
        ids = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts, output_size=total)
        local = ((output['means'].float() - self.origin) / self.extent - self.lower[ids]) / self.width[ids]
        order = morton_key(local, ids).argsort(stable=True)
        ids = ids[order]
        rank = torch.arange(total, device=counts.device) - (counts.cumsum(0) - counts)[ids]
        occupied = self.counts[ids] > 0
        prediction_ids = order[occupied]
        cell_ids = ids[occupied]
        # Integer arithmetic computes floor((rank + .5) * teacher_count / prediction_count).
        target_rank = ((2 * rank[occupied] + 1) * self.counts[cell_ids]) // (2 * counts[cell_ids])
        target_ids = self.starts[cell_ids] + target_rank
        predicted = {k: v[prediction_ids].float() for k, v in output.items()}
        weight = .1 + self.target['opacities'][target_ids]

        def weighted(values):
            return (values * weight).sum() / weight.sum().clamp_min(1e-12)

        position = weighted((local[prediction_ids] - self.local[target_ids]).square().mean(-1))
        covariance = weighted(((log_covariance(predicted) - self.log_cov[target_ids]) / 10).square().mean((-1, -2)))
        color = weighted((predicted['colors'] - self.target['colors'][target_ids]).square().mean((-1, -2)) / (4 * math.pi))
        opacity = (predicted['opacities'] - self.target['opacities'][target_ids]).square().mean()
        empty = output['opacities'][order[~occupied]].float().square().sum() / total
        loss = position + .1 * (covariance + color + opacity) + empty
        coverage = self.counts[counts > 0].sum().float() / self.counts.sum()
        return loss, {k: v.detach() for k, v in dict(set_position=position, set_log_covariance=covariance,
            set_color=color, set_opacity=opacity, set_empty_opacity=empty, set_teacher_count_coverage=coverage).items()}
