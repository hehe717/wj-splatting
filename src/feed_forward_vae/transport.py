"""Cell-wise sampled position transport, used only as a training loss."""
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


def match_positions(predicted, target, cell_size):
    """Return a bijective target permutation for equal-sized point sets."""
    assert predicted.shape == target.shape and predicted.ndim == 2 and predicted.shape[1] == 3
    p = predicted.detach().double().cpu().numpy()
    t = target.detach().double().cpu().numpy()
    scale = cell_size.detach().double().cpu().numpy()
    cost = (((p[:, None] - t[None]) / scale) ** 2).sum(-1)
    return torch.from_numpy(np.asarray(linear_sum_assignment(cost)[1], dtype=np.int64))


class CellTransportTargets:
    """Match independently sampled cell minibatches with equal point mass.

    Cells and teacher points are sampled by teacher opacity mass. Predictions
    are sampled without replacement within each minibatch. Teacher sampling
    uses replacement, so repeated teacher indices approximate discrete mass;
    the bijection applies to sampled rows, not unique original teacher points.
    All sampling uses Torch's CPU RNG. Permuting teacher storage preserves the
    sampling distribution, but need not preserve the path for a fixed seed.
    """

    def __init__(self, gaussians, teacher_ids, cell_size, cells_per_step=64, points_per_cell=128):
        self.means = gaussians['means'].detach().float().cpu()
        self.alpha = gaussians['opacities'].detach().float().cpu()
        teacher_ids = teacher_ids.detach().cpu()
        assert teacher_ids.ndim == 1 and len(teacher_ids) == len(self.means) == len(self.alpha)
        assert teacher_ids.dtype in (torch.int32, torch.int64) and (teacher_ids >= 0).all()
        self.cell_size = cell_size.detach().float().cpu()
        assert self.cell_size.shape == (3,) and torch.isfinite(self.cell_size).all() and (self.cell_size > 0).all()
        assert cells_per_step > 0 and points_per_cell > 0
        self.cells_per_step, self.points_per_cell = cells_per_step, points_per_cell
        valid = (self.alpha > 0).nonzero().flatten()
        assert len(valid) > 0, 'No nontransparent teacher Gaussians'
        ids = teacher_ids[valid]
        self.indices = valid[torch.argsort(ids, stable=True)]
        self.mass = torch.bincount(ids, weights=self.alpha[valid])
        self.counts = torch.bincount(ids, minlength=len(self.mass))
        self.starts = self.counts.cumsum(0) - self.counts

    def _sample_indices(self, counts, mass):
        starts = counts.cumsum(0) - counts
        samples = []
        for cell in torch.multinomial(mass, self.cells_per_step, replacement=True).tolist():
            count = int(counts[cell])
            number = min(self.points_per_cell, count)
            predicted = torch.randperm(count)[:number] + starts[cell]
            candidates = self.indices[self.starts[cell]:self.starts[cell] + self.counts[cell]]
            selected = torch.multinomial(self.alpha[candidates], number, replacement=True)
            samples.append((predicted, candidates[selected]))
        return samples

    def loss(self, output, counts):
        assert counts is not None and counts.ndim == 1 and counts.dtype in (torch.int32, torch.int64)
        counts = counts.detach().cpu()
        assert len(counts) >= len(self.mass) and (counts >= 0).all()
        assert int(counts.sum()) == len(output['means'])
        # Fine grids permit zero predictions in a cell. Allocation CE supervises
        # those missing cells; a point bijection is defined only where points exist.
        available_mass = self.mass * (counts[:len(self.mass)] > 0)
        assert available_mass.sum() > 0, 'No predictions overlap teacher-occupied cells'
        coverage = available_mass.sum() / self.mass.sum()
        samples = self._sample_indices(counts, available_mass)
        lengths = [len(predicted) for predicted, _ in samples]
        predicted = output['means'][torch.cat([p for p, _ in samples]).to(output['means'].device)].float()
        matching = predicted.detach().cpu().split(lengths)
        targets = []
        for points, (_, teacher) in zip(matching, samples):
            target = self.means[teacher]
            targets.append(target[match_positions(points, target, self.cell_size)])
        target = torch.cat(targets).to(predicted.device)
        position = ((predicted - target) / self.cell_size.to(predicted.device)).square().sum(-1)
        loss = torch.stack([part.mean() for part in position.split(lengths)]).mean()
        return loss, {'transport_position': loss.detach(),
                      'transport_covered_teacher_mass_fraction': coverage.to(loss.device),
                      'transport_mean_points_per_cell': loss.new_tensor(sum(lengths) / len(lengths))}
