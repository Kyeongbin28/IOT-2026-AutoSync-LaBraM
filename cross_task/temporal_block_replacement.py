"""EEG temporal residual bridges replacing selected native Transformer blocks.

This is a post-training compression module, not a claim of reproducing ReplaceMe.
Every original channel/time token and the CLS token is retained. The temporal
convolution is shared across electrodes but never crosses electrode boundaries.
Callers own source verification, site selection, model copies and training masks.
"""
from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F


VERSION = 'temporal-low-rank-block-replacement-v1'
SOURCE_METADATA = {
    'version': VERSION,
    'purpose': 'Post-training Transformer-block replacement with EEG-local temporal residual bridges',
    'closest_prior': 'ReplaceMe: https://arxiv.org/abs/2505.02819',
    'difference_from_prior': 'Trainable nonlinear low-rank bridge with within-electrode temporal depthwise convolution; not an official ReplaceMe reproduction.',
    'default_grid': {'channels': 23, 'time_patches': 10, 'features': 200, 'CLS': 1},
    'default_rank': 16,
    'time_kernel': 3,
    'padding': 'One zero on either end of each individual electrode sequence',
    'CLS': 'Same norm/down/GELU/up pointwise path; no temporal convolution',
    'initialization': 'B zero, temporal convolution zero, private-seeded A; exact identity initially',
    'loss': 'FP32 residual MSE / (global detached teacher-residual second moment + 1e-6)',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _positive_integer(value, name):
    require(isinstance(value, Integral) and not isinstance(value, bool) and value > 0,
            name + ' must be a positive integer')
    return int(value)


class TemporalResidualBridge(nn.Module):
    """h + B GELU(z + depthwise_time_conv(z)), z = A LayerNorm(h).

    Inputs are native block states [batch, CLS + channels*time_patches, features]
    with channel-major patch order. A fresh bridge is bit-exact identity for
    finite inputs. CPU initialization restores the caller's CPU random state.
    """

    def __init__(self, embed_dim=200, rank=16, channels=23, time_patches=10,
                 init_seed=5701, norm_eps=1e-6):
        super().__init__()
        self.embed_dim = _positive_integer(embed_dim, 'embed_dim')
        self.rank = _positive_integer(rank, 'rank')
        self.channels = _positive_integer(channels, 'channels')
        self.time_patches = _positive_integer(time_patches, 'time_patches')
        require(self.rank <= self.embed_dim, 'rank must not exceed embed_dim')
        require(isinstance(init_seed, Integral) and not isinstance(init_seed, bool)
                and 0 <= init_seed < 2**63, 'init_seed must be an integer in [0, 2**63)')
        require(isinstance(norm_eps, (int, float)) and not isinstance(norm_eps, bool)
                and math.isfinite(norm_eps) and norm_eps > 0, 'Positive finite norm_eps required')
        self.init_seed, self.norm_eps = int(init_seed), float(norm_eps)
        # All modules are initially CPU modules. Seed only the CPU generator;
        # no CUDA RNG access or global RNG consumption is necessary.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.init_seed)
            self.norm = nn.LayerNorm(self.embed_dim, eps=self.norm_eps)
            self.down = nn.Linear(self.embed_dim, self.rank, bias=False)
            self.temporal = nn.Conv1d(self.rank, self.rank, kernel_size=3,
                                      padding=1, groups=self.rank, bias=False)
            self.up = nn.Linear(self.rank, self.embed_dim, bias=False)
            nn.init.zeros_(self.temporal.weight)
            nn.init.zeros_(self.up.weight)

    def forward(self, x, rel_pos_bias=None, return_attention=False,
                return_qkv=False, lora_gates=None):
        require(rel_pos_bias is None and lora_gates is None,
                'A replacement bridge does not accept attention biases or LoRA gates')
        require(return_attention is False and return_qkv is False,
                'A replacement bridge has no attention or Q/K/V tensors to return')
        require(isinstance(x, torch.Tensor) and x.ndim == 3
                and x.shape[0] > 0 and x.shape[1] == 1 + self.channels*self.time_patches
                and x.shape[2] == self.embed_dim and x.is_floating_point(),
                'Expected floating native state [B, 1+C*T, D] in channel-major order')
        batch_size = x.shape[0]
        z = self.down(self.norm(x))
        eeg = z[:, 1:].reshape(batch_size, self.channels, self.time_patches, self.rank)
        sequences = eeg.permute(0, 1, 3, 2).reshape(
            batch_size*self.channels, self.rank, self.time_patches)
        mixed = sequences + self.temporal(sequences)
        mixed = mixed.reshape(batch_size, self.channels, self.rank, self.time_patches)
        mixed = mixed.permute(0, 1, 3, 2).reshape(
            batch_size, self.channels*self.time_patches, self.rank)
        # CLS can neither receive time-convolution output nor enter EEG mixing.
        corrected = torch.cat((z[:, :1], mixed), dim=1)
        return x + self.up(F.gelu(corrected))

    def configuration(self):
        return {'version': VERSION, 'embed_dim': self.embed_dim, 'rank': self.rank,
                'channels': self.channels, 'time_patches': self.time_patches,
                'init_seed': self.init_seed, 'norm_eps': self.norm_eps,
                'parameters': sum(p.numel() for p in self.parameters()),
                'temporal_kernel': 3, 'CLS_temporal_mixing': False}


def normalized_residual_mse(pred_output, input_tokens, teacher_output, epsilon=1e-6):
    """FP32 residual matching with a detached global energy denominator.

    Both teacher and input targets are treated as constants. The scale is a
    second moment, not an estimate of statistical variance. Adding epsilon
    makes exact zero teacher residuals finite and well-defined.
    """
    require(isinstance(epsilon, (int, float)) and not isinstance(epsilon, bool)
            and math.isfinite(epsilon) and epsilon > 0, 'Positive finite epsilon required')
    require(all(isinstance(v, torch.Tensor) and v.is_floating_point() for v in
                (pred_output, input_tokens, teacher_output)), 'Floating tensors required')
    require(pred_output.shape == input_tokens.shape == teacher_output.shape
            and pred_output.ndim == 3 and pred_output.numel() > 0,
            'Aligned nonempty native-state tensors required')
    require(pred_output.device == input_tokens.device == teacher_output.device,
            'Residual tensors must use one device')
    origin = input_tokens.detach().float()
    target = (teacher_output.detach().float() - origin).detach()
    residual = pred_output.float() - origin
    return F.mse_loss(residual, target) / (target.square().mean() + float(epsilon))


def replace_blocks(model, indices, *, rank=16, channels=23, time_patches=10,
                   init_seed=5701, norm_eps=1e-6):
    """Replace selected blocks of the supplied model, preserving all other modules.

    Mutates only the model passed by the caller; it does not copy a teacher.
    Existing retained-module weights and requires_grad flags are untouched.
    Selection indices are zero based. Each bridge uses init_seed + block index.
    """
    require(hasattr(model, 'blocks') and isinstance(model.blocks, nn.ModuleList),
            'A model with a native ModuleList of blocks is required')
    require(isinstance(indices, (tuple, list)) and len(indices) > 0,
            'An explicit nonempty list or tuple of zero-based block indices is required')
    require(all(isinstance(i, Integral) and not isinstance(i, bool) for i in indices),
            'Integer zero-based block indices required')
    indices = [int(i) for i in indices]
    require(indices == sorted(set(indices)) and min(indices) >= 0
            and max(indices) < len(model.blocks), 'Sorted unique in-range block indices required')
    require(isinstance(init_seed, Integral) and not isinstance(init_seed, bool)
            and 0 <= init_seed < 2**63 - max(indices), 'Valid per-block seed range required')
    require(all(not isinstance(model.blocks[i], TemporalResidualBridge) for i in indices),
            'A bridge cannot be replaced a second time')
    require(hasattr(model, 'embed_dim'), 'Native model embed_dim required')
    before_total = sum(p.numel() for p in model.parameters())
    before_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Validate/construct everything before the first mutation.
    replacements, details = {}, []
    for i in indices:
        old = model.blocks[i]
        reference = next(old.parameters(), None)
        require(reference is not None and reference.is_floating_point(),
                'A native floating-point block is required at every replacement site')
        bridge = TemporalResidualBridge(embed_dim=int(model.embed_dim), rank=rank,
                    channels=channels, time_patches=time_patches,
                    init_seed=int(init_seed)+i, norm_eps=norm_eps)
        bridge.to(device=reference.device, dtype=reference.dtype)
        bridge.train(old.training)
        replacements[i] = bridge
        details.append({'index_0_based': i, 'native_parameters_removed': sum(p.numel() for p in old.parameters()),
                        'native_trainable_parameters_removed': sum(p.numel() for p in old.parameters() if p.requires_grad),
                        'bridge': bridge.configuration()})
    for i, bridge in replacements.items():
        model.blocks[i] = bridge
    return {'version': VERSION, 'indices_0_based': indices, 'replacement_count': len(indices),
            'all_raw_tokens_preserved': True, 'details': details,
            'parameters_before': before_total,
            'parameters_after': sum(p.numel() for p in model.parameters()),
            'trainable_before': before_trainable,
            'trainable_after': sum(p.numel() for p in model.parameters() if p.requires_grad)}
