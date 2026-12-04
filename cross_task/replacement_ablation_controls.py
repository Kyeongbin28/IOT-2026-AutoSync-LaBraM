"""Owned controls for the temporal whole-block replacement ablation.

No source checkpoint loading, data selection, training or GPU access occurs here.
The frozen temporal module is imported without changes. Caller copies the teacher
before replacing selected blocks and owns all training/evaluation boundaries.
"""
from __future__ import annotations

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from temporal_block_replacement import TemporalResidualBridge, require


VERSION = 'temporal-block-replacement-controls-v1'
PERMUTED_TIME_ORDER = (0, 2, 4, 6, 8, 1, 3, 5, 7, 9)
KINDS = ('baseline', 'continued', 'continued_lora', 'delete', 'pointwise',
         'permuted_temporal')


def _validate_state(x, channels, time_patches, embed_dim, rel_pos_bias,
                    return_attention, return_qkv, lora_gates):
    require(rel_pos_bias is None and lora_gates is None,
            'Block controls do not accept attention biases or LoRA gates')
    require(return_attention is False and return_qkv is False,
            'Block controls do not return attention or Q/K/V')
    require(isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[0] > 0
            and x.shape[1:] == (1+channels*time_patches, embed_dim)
            and x.is_floating_point(), 'Expected floating channel-major native block state')


class IdentityBlock(nn.Module):
    """Delete a complete native block while retaining every input token."""

    def __init__(self, embed_dim=200, channels=23, time_patches=10):
        super().__init__()
        for name, value in [('embed_dim', embed_dim), ('channels', channels),
                            ('time_patches', time_patches)]:
            require(isinstance(value, Integral) and not isinstance(value, bool) and value > 0,
                    name+' must be a positive integer')
            setattr(self, name, int(value))

    def forward(self, x, rel_pos_bias=None, return_attention=False,
                return_qkv=False, lora_gates=None):
        _validate_state(x, self.channels, self.time_patches, self.embed_dim,
                        rel_pos_bias, return_attention, return_qkv, lora_gates)
        return x

    def configuration(self):
        return {'version': VERSION, 'kind': 'delete', 'embed_dim': self.embed_dim,
                'channels': self.channels, 'time_patches': self.time_patches,
                'parameters': 0, 'all_raw_tokens_preserved': True}


class PointwiseResidualBridge(TemporalResidualBridge):
    """Same LN/A/GELU/B residual path, without temporal convolution.

    Constructing the original bridge before removing its convolution guarantees
    identical private-seeded A/B initialization. The removed convolution has
    3*rank weights; this is a close-capacity, not exactly equal-capacity control.
    """

    def __init__(self, embed_dim=200, rank=16, channels=23, time_patches=10,
                 init_seed=5701, norm_eps=1e-6):
        super().__init__(embed_dim=embed_dim, rank=rank, channels=channels,
                         time_patches=time_patches, init_seed=init_seed, norm_eps=norm_eps)
        del self.temporal

    def forward(self, x, rel_pos_bias=None, return_attention=False,
                return_qkv=False, lora_gates=None):
        _validate_state(x, self.channels, self.time_patches, self.embed_dim,
                        rel_pos_bias, return_attention, return_qkv, lora_gates)
        z = self.down(self.norm(x))
        return x + self.up(F.gelu(z))

    def configuration(self):
        result = super().configuration()
        result.update(version=VERSION, kind='pointwise', temporal_kernel=None,
                      temporal_mixing=False, CLS_temporal_mixing=False,
                      parameters=sum(p.numel() for p in self.parameters()),
                      parameter_difference_from_temporal=-3*self.rank,
                      parameters_fewer_than_temporal=3*self.rank)
        return result


class PermutedTemporalResidualBridge(TemporalResidualBridge):
    """Equal-parameter artificial-neighborhood temporal control.

    Only the convolution receives the permuted time sequence. Its output is
    unpermuted before addition to the original low-rank z. Token positions,
    channel membership, pointwise path, CLS, and all learned weight shapes are
    unchanged. The fixed permutation is not a repeated random-draw experiment.
    Index-selection overhead belongs to actual measured inference/training cost.
    """

    def __init__(self, embed_dim=200, rank=16, channels=23, time_patches=10,
                 init_seed=5701, norm_eps=1e-6, permutation=None):
        super().__init__(embed_dim=embed_dim, rank=rank, channels=channels,
                         time_patches=time_patches, init_seed=init_seed, norm_eps=norm_eps)
        order = PERMUTED_TIME_ORDER if permutation is None else tuple(permutation)
        require(len(order) == self.time_patches and all(isinstance(i, Integral)
                and not isinstance(i, bool) for i in order)
                and sorted(order) == list(range(self.time_patches)),
                'A bijection of the complete within-electrode time axis is required')
        order = torch.tensor(order, dtype=torch.long)
        self.register_buffer('time_permutation', order, persistent=True)
        self.register_buffer('inverse_time_permutation', torch.argsort(order), persistent=True)

    def forward(self, x, rel_pos_bias=None, return_attention=False,
                return_qkv=False, lora_gates=None):
        _validate_state(x, self.channels, self.time_patches, self.embed_dim,
                        rel_pos_bias, return_attention, return_qkv, lora_gates)
        batch_size = x.shape[0]
        z = self.down(self.norm(x))
        eeg = z[:, 1:].reshape(batch_size, self.channels, self.time_patches, self.rank)
        sequences = eeg.permute(0, 1, 3, 2).reshape(
            batch_size*self.channels, self.rank, self.time_patches)
        shuffled = sequences.index_select(2, self.time_permutation)
        correction = self.temporal(shuffled).index_select(2, self.inverse_time_permutation)
        mixed = sequences + correction
        mixed = mixed.reshape(batch_size, self.channels, self.rank, self.time_patches)
        mixed = mixed.permute(0, 1, 3, 2).reshape(
            batch_size, self.channels*self.time_patches, self.rank)
        corrected = torch.cat((z[:, :1], mixed), dim=1)
        return x + self.up(F.gelu(corrected))

    def configuration(self):
        result = super().configuration()
        result.update(version=VERSION, kind='permuted_temporal',
                      permutation=self.time_permutation.detach().cpu().tolist(),
                      inverse_permutation=self.inverse_time_permutation.detach().cpu().tolist(),
                      permutation_scope='convolution input/output within each electrode only',
                      temporal_neighborhood='fixed artificial neighborhood, not a random-draw experiment',
                      parameter_difference_from_temporal=0,
                      timing_note='Index selection overhead is included in actual measured cost')
        return result


def replace_control_blocks(model, indices, kind, *, rank=16, channels=23,
                           time_patches=10, init_seed=20261204, norm_eps=1e-6):
    """Modify only the supplied model; baseline/continued are explicit no-ops.

    Indices are the fixed zero-based sites selected by the preceding pilot.
    All constructions/validations finish before the first block mutation.
    """
    require(kind in KINDS, 'Unknown ablation kind: '+str(kind))
    require(hasattr(model, 'blocks') and isinstance(model.blocks, nn.ModuleList)
            and hasattr(model, 'embed_dim'), 'Native model block list/embed_dim required')
    require(isinstance(indices, (tuple, list)) and len(indices) > 0,
            'Explicit selected sites are required for every comparison')
    require(all(isinstance(i, Integral) and not isinstance(i, bool) for i in indices),
            'Integer zero-based selected sites required')
    indices = [int(i) for i in indices]
    require(indices == sorted(set(indices)) and min(indices) >= 0
            and max(indices) < len(model.blocks), 'Sorted unique in-range selected sites required')
    require(isinstance(init_seed, Integral) and not isinstance(init_seed, bool)
            and 0 <= init_seed < 2**63-max(indices), 'Valid private seed range required')
    before = sum(p.numel() for p in model.parameters())
    metadata = {'version': VERSION, 'kind': kind, 'selected_indices_0_based': indices,
                'all_raw_tokens_preserved': True, 'parameters_before': before}
    if kind in ('baseline', 'continued', 'continued_lora'):
        metadata.update(replacement_count=0, parameters_after=before, details=[])
        return metadata
    require(all(not isinstance(model.blocks[i], (IdentityBlock, TemporalResidualBridge)) for i in indices),
            'Controls require untouched native blocks at every selected site')
    pending, details = {}, []
    for index in indices:
        old = model.blocks[index]
        reference = next(old.parameters(), None)
        require(reference is not None and reference.is_floating_point(),
                'A floating native block is required at every selected site')
        if kind == 'delete':
            new = IdentityBlock(embed_dim=int(model.embed_dim), channels=channels,
                                time_patches=time_patches)
        else:
            bridge_class = (PointwiseResidualBridge if kind == 'pointwise'
                            else PermutedTemporalResidualBridge)
            new = bridge_class(embed_dim=int(model.embed_dim), rank=rank,
                    channels=channels, time_patches=time_patches,
                    init_seed=int(init_seed)+index, norm_eps=norm_eps)
        new.to(device=reference.device, dtype=reference.dtype)
        new.train(old.training)
        pending[index] = new
        details.append({'index_0_based': index,
                        'native_parameters_removed': sum(p.numel() for p in old.parameters()),
                        'replacement': new.configuration()})
    for index, new in pending.items():
        model.blocks[index] = new
    metadata.update(replacement_count=len(indices), details=details,
                    parameters_after=sum(p.numel() for p in model.parameters()))
    return metadata
