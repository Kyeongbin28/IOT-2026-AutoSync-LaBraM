"""CPU tests of temporal locality, target isolation and native replacement safety."""
import copy
from pathlib import Path
import sys
import unittest

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/'LaBraM'))
from temporal_block_replacement import (TemporalResidualBridge,
    normalized_residual_mse, replace_blocks)


class TemporalReplacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_zero_up_is_exact_identity_and_private_seed(self):
        torch.manual_seed(13)
        state = torch.get_rng_state().clone()
        a = TemporalResidualBridge(init_seed=721)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        b = TemporalResidualBridge(init_seed=721)
        c = TemporalResidualBridge(init_seed=722)
        self.assertTrue(torch.equal(a.down.weight, b.down.weight))
        self.assertFalse(torch.equal(a.down.weight, c.down.weight))
        x = torch.randn(2, 231, 200)
        self.assertTrue(torch.equal(a(x), x))
        self.assertEqual(sum(p.numel() for p in a.parameters()), 6848)
        self.assertEqual(a.temporal.groups, 16)

    def active_bridge(self):
        bridge = TemporalResidualBridge(embed_dim=12, rank=3, channels=3,
                                        time_patches=5, init_seed=82).double()
        with torch.no_grad():
            bridge.up.weight.fill_(.2)
            bridge.temporal.weight.fill_(.3)
        return bridge

    def test_temporal_neighbor_influence_never_crosses_electrode(self):
        b = self.active_bridge()
        torch.manual_seed(19)
        x = torch.randn(1, 16, 12, dtype=torch.double)
        # Perturb the final patch of electrode0. A wrongly flattened temporal
        # convolution would also change the first patch of electrode1.
        y = x.clone(); y[:, 5, 0] += 2.
        delta = b(y)-b(x)
        changed = delta.abs().sum(-1)[0] > 1e-12
        self.assertEqual(torch.nonzero(changed).flatten().tolist(), [4, 5])
        # Middle patch affects exactly its same-electrode immediate neighbors.
        y = x.clone(); y[:, 8, 1] -= 3.
        changed = ((b(y)-b(x)).abs().sum(-1)[0] > 1e-12)
        self.assertEqual(torch.nonzero(changed).flatten().tolist(), [7, 8, 9])

    def test_cls_and_eeg_are_independent_in_bridge(self):
        b = self.active_bridge()
        x = torch.randn(2, 16, 12, dtype=torch.double)
        cls = x.clone(); cls[:, 0, 0] += 5.
        self.assertTrue(torch.equal(b(x)[:, 1:], b(cls)[:, 1:]))
        eeg = x.clone(); eeg[:, 6, 1] += 3.
        self.assertTrue(torch.equal(b(x)[:, 0], b(eeg)[:, 0]))
        z = b.down(b.norm(x[:, :1]))
        # The independent oracle uses a different GEMM batch size; allow only
        # double-precision rounding while testing the shared pointwise formula.
        self.assertTrue(torch.allclose(b(x)[:, :1], x[:, :1]+b.up(torch.nn.functional.gelu(z)),
                                       atol=1e-12, rtol=1e-12))

    def test_zero_up_first_gradient_then_full_branch_can_learn(self):
        torch.manual_seed(97)
        b = TemporalResidualBridge(embed_dim=12, rank=3, channels=3, time_patches=5)
        x = torch.randn(4, 16, 12)
        teacher = x + .2*torch.randn_like(x)
        opt = torch.optim.SGD(b.parameters(), lr=.02)
        normalized_residual_mse(b(x), x, teacher).backward()
        self.assertGreater(float(b.up.weight.grad.abs().sum()), 0.)
        self.assertEqual(float(b.down.weight.grad.abs().sum()), 0.)
        self.assertEqual(float(b.temporal.weight.grad.abs().sum()), 0.)
        opt.step(); opt.zero_grad(set_to_none=True)
        normalized_residual_mse(b(x), x, teacher).backward()
        for p in (b.down.weight, b.temporal.weight, b.up.weight, b.norm.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_loss_scale_is_global_and_targets_have_no_gradient(self):
        x = torch.zeros(1, 2, 2, requires_grad=True)
        teacher = torch.tensor([[[2., 0.], [0., 0.]]], requires_grad=True)
        pred = torch.zeros_like(x, requires_grad=True)
        loss = normalized_residual_mse(pred, x, teacher)
        self.assertAlmostEqual(float(loss), 1./(1.+1e-6), places=7)
        loss.backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(teacher.grad)
        self.assertIsNotNone(pred.grad)
        empty_target_loss = normalized_residual_mse(pred.detach(), x.detach(), x.detach())
        self.assertEqual(float(empty_target_loss), 0.)

    def test_rejects_wrong_shapes_flags_and_invalid_replacement_transaction(self):
        b = TemporalResidualBridge()
        x = torch.randn(1, 231, 200)
        for bad in (torch.randn(1, 230, 200), torch.randn(1, 231, 199),
                    torch.randn(0, 231, 200), torch.ones(1, 231, 200, dtype=torch.int64)):
            with self.assertRaises(ValueError): b(bad)
        for kwargs in ({'rel_pos_bias': torch.zeros(1)}, {'lora_gates': torch.zeros(1)},
                       {'return_attention': True}, {'return_qkv': True}):
            with self.assertRaises(ValueError): b(x, **kwargs)
        with self.assertRaises(ValueError): normalized_residual_mse(x, x[:, :-1], x)
        with self.assertRaises(ValueError): normalized_residual_mse(x, x, x, epsilon=0.)

    @unittest.skipUnless(__import__("importlib").util.find_spec("modeling_finetune") is not None, "Optional patched public LaBraM checkout is unavailable; see README")
    def test_native_student_keeps_teacher_stem_positions_and_retained_weights(self):
        from modeling_finetune import labram_base_patch200_200
        import utils
        torch.manual_seed(221)
        teacher = labram_base_patch200_200(num_classes=1, qkv_bias=False,
            use_abs_pos_emb=True, use_rel_pos_bias=False, drop_path_rate=.1,
            init_scale=.001, init_values=.1)
        teacher.set_attention_backend('sdpa'); teacher.enable_qv_lora(8, 16)
        teacher.eval()
        teacher_state = {n: p.detach().clone() for n, p in teacher.state_dict().items()}
        student = copy.deepcopy(teacher)
        before_ids = [id(v) for v in student.blocks]
        for indices in ([2, 2], [8, 3], [-1, 4], [3, 12], [True], []):
            with self.assertRaises(ValueError): replace_blocks(student, indices)
            self.assertEqual(before_ids, [id(v) for v in student.blocks])
        info = replace_blocks(student, [3, 7], init_seed=20261204)
        self.assertEqual(info['replacement_count'], 2)
        self.assertEqual(info['trainable_before'], 77401)
        self.assertEqual(info['trainable_after'], 78297)
        self.assertEqual(len(student.blocks), 12)
        self.assertLess(info['parameters_after'], info['parameters_before'])
        for n, v in teacher.state_dict().items():
            self.assertTrue(torch.equal(v, teacher_state[n]))
            if not (n.startswith('blocks.3.') or n.startswith('blocks.7.')):
                self.assertTrue(torch.equal(student.state_dict()[n], v), n)
        for i in (3, 7):
            self.assertIsInstance(student.blocks[i], TemporalResidualBridge)
            self.assertEqual(student.blocks[i].init_seed, 20261204+i)
        with self.assertRaises(ValueError): replace_blocks(student, [3])
        channels = ['FP1','FP2','F3','F4','C3','C4','P3','P4','O1','O2','F7','F8',
                    'T3','T4','T5','T6','A1','A2','FZ','CZ','PZ','T1','T2']
        chans = utils.get_input_chans(channels)
        captured = []
        hook = student.patch_embed.register_forward_hook(lambda m, a, o: captured.append(o.detach().clone()))
        x = torch.randn(1, 23, 10, 200)
        with torch.no_grad():
            result = student(x, input_chans=chans)
            native_stem = teacher.patch_embed(x)
        hook.remove()
        self.assertEqual(result.shape, (1, 1))
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(captured[0], native_stem))
        for n, v in teacher.state_dict().items():
            self.assertTrue(torch.equal(v, teacher_state[n]))


if __name__ == '__main__':
    unittest.main()
