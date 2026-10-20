"""Unordered teacher geometry targets used only in the training loss."""
import numpy as np
from scipy.spatial import cKDTree
import torch

from model import quaternion_matrix


def normalized_covariance(scales, quats):
    # Normalize before squaring to handle very thin teacher Gaussians in FP32.
    relative = scales / scales.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    transform = quaternion_matrix(quats) * relative[:, None, :]
    return transform @ transform.transpose(-1, -2)


class GeometryTargets:
    """Symmetric nearest-neighbor supervision without Gaussian-order matching.

    Trees contain every nontransparent teacher and eligible predicted center;
    optional occupancy restricts predictions to teacher-occupied cells. Only
    the query points are sampled. Neighbor indices are detached, while
    gathered prediction attributes retain their gradients. Nearby distinct
    surfaces can have ambiguous correspondences, so appearance and opacity
    remain supervised by rendering rather than nearest-neighbor regression,
    with an optional empty-cell opacity penalty.
    """

    def __init__(self, gaussians, cell_size, samples=16384, occupied_cells=None, covariance_weight=.02):
        if not np.isfinite(covariance_weight) or covariance_weight < 0:
            raise ValueError('covariance_weight must be finite and nonnegative')
        self.covariance_weight = float(covariance_weight)
        self.teacher = {key: gaussians[key].detach().float()
                        for key in ('means', 'scales', 'quats')}
        self.cell_size = cell_size.detach().float()
        self.samples = samples
        if occupied_cells is not None:
            assert occupied_cells.ndim == 1 and occupied_cells.dtype == torch.bool
        self.occupied_cells = None if occupied_cells is None else occupied_cells.detach().cpu()
        alpha = gaussians['opacities'].detach().float().cpu()
        self.valid = (alpha > 0).nonzero().flatten()
        self.alpha = alpha[self.valid]
        self.centers = self.teacher['means'].cpu()[self.valid].numpy()
        self.tree = cKDTree(self.centers)

    def _terms(self, output, predicted_ids, teacher_ids, weights):
        device = output['means'].device
        predicted_ids, teacher_ids = predicted_ids.to(device), teacher_ids.to(device)
        weights = weights.to(device).detach()
        predicted = {key: output[key][predicted_ids].float() for key in self.teacher}
        target = {key: value[teacher_ids] for key, value in self.teacher.items()}
        position = ((predicted['means'] - target['means']) / self.cell_size).square().sum(-1)
        # Sorted principal scales and covariance avoid quaternion-sign and
        # principal-axis permutation dependence.
        ps = predicted['scales'].sort(-1).values.clamp_min(1e-12).log()
        ts = target['scales'].sort(-1).values.clamp_min(1e-12).log()
        log_scale = (ps - ts).square().mean(-1)
        pc = normalized_covariance(predicted['scales'], predicted['quats'])
        tc = normalized_covariance(target['scales'], target['quats'])
        covariance = (pc - tc).square().sum((-1, -2))
        return torch.stack([(term * weights).sum() / weights.sum().clamp_min(1e-8)
                            for term in (position, log_scale, covariance)])

    def loss(self, output, counts=None):
        """Return the loss and detached scalar tensor diagnostics.

        Random queries use Torch's CPU RNG, which the training checkpoint saves.
        The predicted-center tree is rebuilt because the decoder moves centers.
        """
        centers = output['means'].detach().float().cpu().numpy()
        count = len(centers)
        eligible = torch.arange(count)
        empty_opacity = output['means'].new_zeros(())
        empty_fraction = output['means'].new_zeros(())
        if self.occupied_cells is not None:
            assert counts is not None and counts.ndim == 1 and len(counts) == len(self.occupied_cells)
            assert counts.dtype in (torch.int32, torch.int64)
            counts = counts.detach().cpu()
            assert (counts >= 0).all() and int(counts.sum()) == count
            cell_ids = torch.repeat_interleave(torch.arange(len(counts)), counts, output_size=count)
            occupied = self.occupied_cells[cell_ids]
            eligible = occupied.nonzero().flatten()
            assert len(eligible) > 0, 'No predictions in teacher-occupied cells'
            empty = (~occupied).nonzero().flatten()
            empty_fraction = output['means'].new_tensor(len(empty) / count)
            if len(empty):
                empty_opacity = output['opacities'][empty.to(output['opacities'].device)].float().square().mean()
        predicted_ids = (eligible if len(eligible) <= self.samples else
                         eligible[torch.randint(len(eligible), (self.samples,))])
        neighbors = self.tree.query(centers[predicted_ids.numpy()], workers=4)[1]
        forward_ids = self.valid[torch.from_numpy(np.asarray(neighbors, dtype=np.int64))]

        if len(self.valid) <= self.samples:
            target_samples = torch.arange(len(self.valid))
            reverse_weights = self.alpha
        else:
            target_samples = torch.multinomial(self.alpha, self.samples, replacement=True)
            reverse_weights = torch.ones(self.samples)
        predicted_tree = cKDTree(centers[eligible.numpy()])
        reverse_neighbors = predicted_tree.query(self.centers[target_samples.numpy()], workers=4)[1]
        reverse_ids = eligible[torch.from_numpy(np.asarray(reverse_neighbors, dtype=np.int64))]
        teacher_ids = self.valid[target_samples]

        with torch.autocast(device_type=output['means'].device.type, enabled=False):
            # Detached opacity prevents reducing the auxiliary loss by making
            # predictions transparent. Reverse coverage is teacher-weighted.
            forward_weights = output['opacities'][predicted_ids.to(output['means'].device)].detach().float()
            forward = self._terms(output, predicted_ids, forward_ids, forward_weights)
            reverse = self._terms(output, reverse_ids, teacher_ids, reverse_weights)
            position, log_scale, covariance = (forward + reverse) * .5
            loss = position + .02 * log_scale + self.covariance_weight * covariance + empty_opacity
        return loss, {'geometry_position': position.detach(),
                      'geometry_log_scale': log_scale.detach(),
                      'geometry_covariance': covariance.detach(),
                      'geometry_empty_opacity': empty_opacity.detach(),
                      'geometry_empty_fraction': empty_fraction.detach()}
