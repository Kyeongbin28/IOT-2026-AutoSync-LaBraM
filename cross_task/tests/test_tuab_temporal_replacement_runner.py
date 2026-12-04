"""CPU-only protocol, objective, cohort and gradient-mask checks."""
from __future__ import annotations

from copy import deepcopy
import argparse
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'LaBraM'))
import run_tuab_temporal_replacement as runner
import temporal_block_replacement as bridge_module


class RunnerTests(unittest.TestCase):
    def test_train_score_pair_constraints_and_deterministic_ties(self):
        scores=np.ones(12); scores[0]=scores[11]=-100
        scores[1]=.01; scores[2]=.02; scores[4]=.03
        self.assertEqual(runner.choose_blocks(scores),[1,4])
        self.assertEqual(runner.choose_blocks(np.ones(12)),[1,3])
        with self.assertRaises(ValueError): runner.choose_blocks(np.full(12,np.nan))
        with self.assertRaises(ValueError): runner.choose_blocks(np.ones(11))

    def test_train_only_cohorts_disjoint_full_and_label_independent(self):
        files=[f'record_{i:06d}.pkl' for i in range(5000)]
        cohorts=runner.training_cohorts(files)
        self.assertEqual({k:len(v) for k,v in cohorts.items()},
                         {'local_fit':512,'recovery':4096,'profile':64})
        arrays=list(cohorts.values()); flat=sum(arrays,[])
        self.assertEqual(len(set(flat)),4672)
        self.assertEqual(cohorts,runner.training_cohorts(files))
        with self.assertRaises(ValueError): runner.training_cohorts(files[:4671])
        with self.assertRaises(ValueError): runner.training_cohorts(files[:-1]+[files[0]])

    def test_frozen_optimizer_schedule_all_successful_updates(self):
        rates=np.asarray([runner.learning_rate(i) for i in range(800)])
        self.assertAlmostEqual(rates[39],1e-4,places=15)
        self.assertAlmostEqual(rates[-1],1e-6,places=15)
        self.assertTrue(np.isfinite(rates).all())
        self.assertTrue((np.diff(rates[:40])>0).all())
        self.assertTrue((np.diff(rates[40:])<=0).all())
        for bad in (-1,800,True):
            with self.assertRaises(ValueError): runner.learning_rate(bad)

    def test_recovery_order_covers_cohort_and_exact_observation_budget(self):
        first=np.concatenate([runner.recovery_positions(i) for i in range(64)])
        self.assertEqual(sorted(first.tolist()),list(range(4096)))
        all_batches=[runner.recovery_positions(i) for i in range(800)]
        self.assertEqual(sum(len(b) for b in all_batches),51200)
        self.assertTrue(all(len(set(b.tolist()))==64 for b in all_batches))
        self.assertFalse(np.array_equal(runner.recovery_positions(0),runner.recovery_positions(64)))
        self.assertTrue(np.array_equal(runner.recovery_positions(799),all_batches[-1]))

    def test_bernoulli_KL_direction_temperature_and_detached_teacher(self):
        s=torch.tensor([-3.,.2,4.],dtype=torch.float64,requires_grad=True)
        t=torch.tensor([2.,-.5,1.],dtype=torch.float64,requires_grad=True)
        p=torch.sigmoid(t.detach()/2); q=torch.sigmoid(s.detach()/2)
        expected=4*(p*torch.log(p/q)+(1-p)*torch.log((1-p)/(1-q))).mean()
        actual=runner.bernoulli_kd(s,t)
        self.assertAlmostEqual(float(actual),float(expected),places=6)
        actual.backward()
        self.assertTrue(torch.isfinite(s.grad).all()); self.assertIsNone(t.grad)
        self.assertAlmostEqual(float(runner.bernoulli_kd(t.detach(),t.detach())),0.,places=7)
        self.assertTrue(torch.isfinite(runner.bernoulli_kd(torch.tensor([-1000.,1000.]),torch.tensor([1000.,-1000.]))))

    @unittest.skipUnless(__import__("importlib").util.find_spec("modeling_finetune") is not None, "Optional patched public LaBraM checkout is unavailable; see README")
    def test_actual_native_trainable_mask_and_frozen_hash(self):
        from modeling_finetune import NeuralTransformer
        model=NeuralTransformer(EEG_size=2000,patch_size=200,num_classes=1,
            embed_dim=200,depth=12,num_heads=10,mlp_ratio=4.,qkv_bias=False,
            norm_layer=lambda d:torch.nn.LayerNorm(d,eps=1e-6),init_values=.1)
        model.enable_qv_lora(8,16)
        _,count=runner.activate_trainables(model,bridge_module.TemporalResidualBridge)
        self.assertEqual(count,77401)
        student=deepcopy(model)
        bridge_module.replace_blocks(student,[3,8],rank=16,init_seed=20261204)
        names,count=runner.activate_trainables(student,bridge_module.TemporalResidualBridge)
        self.assertEqual(count,78297)
        self.assertTrue(any(n.startswith('blocks.3.temporal.') for n in names))
        self.assertFalse(any(n.startswith('patch_embed.') for n in names))
        self.assertFalse(any('qkv.weight' in n for n in names))
        frozen=runner.frozen_parameter_hash(student)
        with torch.no_grad(): student.head.weight.add_(1.)
        self.assertEqual(frozen,runner.frozen_parameter_hash(student))
        with torch.no_grad(): student.blocks[0].attn.qkv.weight.add_(.001)
        self.assertNotEqual(frozen,runner.frozen_parameter_hash(student))

    def test_output_cannot_overwrite_sources_and_fixed_pilot_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            r=Path(directory)
            args=argparse.Namespace(seed=0,rank=16,local_steps=300,recovery_steps=800,batch_size=64,threads=4,
                repo=r/'repo',data_root=r/'data',registry=r/'parents'/'registry.json',protocol=r/'protocol'/'p.json',
                original_study=r/'prior',output=r/'new')
            runner.validate_config(args)
            args.rank=8
            with self.assertRaises(ValueError): runner.validate_config(args)
            args.rank=16; args.output=args.data_root/'overwrite'
            with self.assertRaises(ValueError): runner.validate_config(args)
            args.output=r/'parents'
            with self.assertRaises(ValueError): runner.validate_config(args)


if __name__=='__main__':
    torch.set_num_threads(4)
    unittest.main()
