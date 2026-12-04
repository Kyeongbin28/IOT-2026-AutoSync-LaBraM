"""CPU controls: equal initialization, real temporal neighborhood and source safety."""
import copy
from pathlib import Path
import sys
import unittest

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent/'LaBraM'))
from temporal_block_replacement import TemporalResidualBridge
from replacement_ablation_controls import (IdentityBlock, PointwiseResidualBridge,
    PermutedTemporalResidualBridge, PERMUTED_TIME_ORDER, replace_control_blocks)


class AblationControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_identity_is_real_skip_with_input_gradient(self):
        block = IdentityBlock(embed_dim=8, channels=2, time_patches=10)
        x = torch.randn(2, 21, 8, requires_grad=True)
        result = block(x, rel_pos_bias=None, lora_gates=None)
        self.assertIs(result, x)
        self.assertEqual(sum(p.numel() for p in block.parameters()), 0)
        result.square().sum().backward()
        self.assertTrue(torch.equal(x.grad, 2*x.detach()))
        for kwargs in [{'return_attention': True}, {'return_qkv': True},
                       {'rel_pos_bias': torch.zeros(1)}, {'lora_gates': torch.zeros(1)}]:
            with self.assertRaises(ValueError): block(x, **kwargs)

    def test_pointwise_matches_zero_convolution_with_identical_shared_weights(self):
        state = torch.get_rng_state().clone()
        temporal = TemporalResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10, init_seed=77).double()
        pointwise = PointwiseResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10, init_seed=77).double()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(temporal.down.weight, pointwise.down.weight))
        self.assertFalse(hasattr(pointwise, 'temporal'))
        with torch.no_grad():
            temporal.up.weight.fill_(.2)
            pointwise.up.weight.copy_(temporal.up.weight)
        x = torch.randn(3, 21, 8, dtype=torch.double)
        self.assertTrue(torch.equal(temporal(x), pointwise(x)))
        self.assertEqual(sum(p.numel() for p in PointwiseResidualBridge().parameters()), 6800)
        self.assertEqual(PointwiseResidualBridge().configuration()['parameter_difference_from_temporal'], -48)

    def test_identity_permutation_exactly_recovers_original_temporal_path(self):
        temporal = TemporalResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10, init_seed=83).double()
        control = PermutedTemporalResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10,
                                                  init_seed=83, permutation=tuple(range(10))).double()
        with torch.no_grad():
            temporal.up.weight.fill_(.3)
            temporal.temporal.weight.fill_(.2)
        missing = control.load_state_dict(temporal.state_dict(), strict=False)
        self.assertEqual(set(missing.missing_keys), {'time_permutation', 'inverse_time_permutation'})
        self.assertFalse(missing.unexpected_keys)
        x = torch.randn(3, 21, 8, dtype=torch.double)
        self.assertTrue(torch.equal(temporal(x), control(x)))

    def test_fixed_permutation_changes_only_within_electrode_neighborhood(self):
        temporal = TemporalResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10, init_seed=17).double()
        control = PermutedTemporalResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10,
                                                  init_seed=17).double()
        with torch.no_grad():
            temporal.up.weight.fill_(.2)
            temporal.temporal.weight.fill_(.3)
        control.load_state_dict(temporal.state_dict(), strict=False)
        x = torch.randn(1, 21, 8, dtype=torch.double)
        changed = x.clone(); changed[:, 1, 0] += 2.
        native_mask = ((temporal(changed)-temporal(x)).abs().sum(-1)[0] > 1e-12)
        artificial_mask = ((control(changed)-control(x)).abs().sum(-1)[0] > 1e-12)
        self.assertEqual(torch.nonzero(native_mask).flatten().tolist(), [1, 2])
        self.assertEqual(torch.nonzero(artificial_mask).flatten().tolist(), [1, 3])
        self.assertTrue(torch.equal(control(x)[:, 0], control(changed)[:, 0]))
        cls = x.clone(); cls[:, 0, 1] -= 3.
        self.assertTrue(torch.equal(control(x)[:, 1:], control(cls)[:, 1:]))
        self.assertEqual(control.time_permutation.tolist(), list(PERMUTED_TIME_ORDER))
        self.assertEqual(PERMUTED_TIME_ORDER[0], 0)
        self.assertEqual(PERMUTED_TIME_ORDER[-1], 9)
        self.assertTrue(all(abs(a-b) != 1 for a,b in zip(PERMUTED_TIME_ORDER, PERMUTED_TIME_ORDER[1:])))

    def test_equal_capacity_buffers_and_nonzero_gradient_paths(self):
        temporal = TemporalResidualBridge()
        control = PermutedTemporalResidualBridge()
        self.assertEqual(sum(p.numel() for p in temporal.parameters()),
                         sum(p.numel() for p in control.parameters()))
        self.assertEqual(sum(p.numel() for p in control.parameters()), 6848)
        self.assertEqual(set(dict(control.named_buffers())),
                         {'time_permutation', 'inverse_time_permutation'})
        tiny = PermutedTemporalResidualBridge(embed_dim=8, rank=2, channels=2, time_patches=10)
        with torch.no_grad(): tiny.up.weight.fill_(.1)
        x = torch.randn(2, 21, 8, requires_grad=True)
        target = torch.randn_like(x)
        (tiny(x)-target).square().mean().backward()
        for p in (tiny.up.weight, tiny.down.weight, tiny.temporal.weight, tiny.norm.weight):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_invalid_permutation_or_grid_is_rejected(self):
        for permutation in [(0,)*10, tuple(range(9)), tuple(range(1,11)), tuple([True]+list(range(1,10)))]:
            with self.assertRaises(ValueError): PermutedTemporalResidualBridge(permutation=permutation)
        for block in (IdentityBlock(), PointwiseResidualBridge(), PermutedTemporalResidualBridge()):
            with self.assertRaises(ValueError): block(torch.randn(1,230,200))
            with self.assertRaises(ValueError): block(torch.ones(1,231,200,dtype=torch.long))

    @unittest.skipUnless(__import__("importlib").util.find_spec("modeling_finetune") is not None, "Optional patched public LaBraM checkout is unavailable; see README")
    def test_native_replacement_controls_preserve_all_other_weights_and_actual_counts(self):
        from modeling_finetune import labram_base_patch200_200
        from run_tuab_temporal_replacement import activate_trainables
        torch.manual_seed(111)
        teacher = labram_base_patch200_200(num_classes=1, qkv_bias=False, use_abs_pos_emb=True,
                    use_rel_pos_bias=False, drop_path_rate=.1, init_scale=.001, init_values=.1)
        teacher.enable_qv_lora(8,16); teacher.eval()
        saved = {n:p.detach().clone() for n,p in teacher.state_dict().items()}
        counts = {'continued_lora':77401, 'delete':64601, 'pointwise':78201,
                  'permuted_temporal':78297}
        for kind, expected in counts.items():
            student = copy.deepcopy(teacher)
            ids = [id(v) for v in student.blocks]
            for bad in ([9,7],[7,7],[-1,9],[7,12]):
                with self.assertRaises(ValueError): replace_control_blocks(student,bad,kind)
                self.assertEqual(ids,[id(v) for v in student.blocks])
            info = replace_control_blocks(student,[7,9],kind)
            _,count = activate_trainables(student, TemporalResidualBridge)
            self.assertEqual(count,expected)
            self.assertEqual(info['replacement_count'],0 if kind=='continued_lora' else 2)
            for n,p in saved.items():
                self.assertTrue(torch.equal(teacher.state_dict()[n],p),n)
                if not n.startswith(('blocks.7.','blocks.9.')) or kind=='continued_lora':
                    self.assertTrue(torch.equal(student.state_dict()[n],p),n)
            if kind != 'continued_lora':
                with self.assertRaises(ValueError): replace_control_blocks(student,[7,9],kind)


if __name__ == '__main__':
    unittest.main()
