"""CPU-only evidence guards; never open a real EEG array or use a GPU."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import evaluate_tuab_replacement_ablation as evaluator


def rows_for(tmp):
    rows = []
    for seed in evaluator.SEEDS:
        for mode in evaluator.MODES:
            p = tmp/f'{seed}-{mode}.pth'
            p.write_bytes(f'PRIVATE CPU EXECUTION FIXTURE {seed}/{mode}'.encode())
            rows.append({'seed':seed,'mode':mode,'selected_step':0,'selected_blocks_zero_based':[3,7],
                'selected_checkpoint':{'path':str(p.resolve()),'sha256':evaluator.digest(p),
                    'format':'original_lora_source' if mode=='baseline' else 'replacement_ablation_v1'}})
    return rows


class EvaluationGuards(unittest.TestCase):
    def test_matrix_requires_all_six_by_three_and_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            registry={'complete':True,'frozen':True,'resources_complete':True,'models':rows_for(Path(d))}
            self.assertEqual(len(evaluator.validate_matrix(registry)),18)
            for mutate in (lambda r:r.update(resources_complete=False),
                           lambda r:r['models'].pop(),
                           lambda r:r['models'].__setitem__(1,deepcopy(r['models'][0])),
                           lambda r:r['models'][1].update(selected_blocks_zero_based=[4,8]),
                           lambda r:r['models'][0].update(selected_step=123)):
                bad=deepcopy(registry);mutate(bad)
                with self.assertRaises(ValueError):evaluator.validate_matrix(bad)

    def test_weighted_bootstrap_matches_expanded_patient_resampling_with_ties(self):
        y=np.array([0,1,0,1,0,1,0,1],dtype=np.int64)
        p=np.array([.1,.5,.5,.8,.8,.8,.2,.2])
        inverse=np.repeat(np.arange(4),2)
        counts=np.array([[1,1,1,1],[2,0,1,1],[0,3,1,0],[1,0,0,3]],dtype=np.int32)
        actual=evaluator.weighted_metric_draws(y,p,inverse,counts,chunk=2)
        for i, row in enumerate(counts):
            expanded=np.repeat(np.arange(len(y)),row[inverse])
            expected=[balanced_accuracy_score(y[expanded],p[expanded]>=.5),
                      roc_auc_score(y[expanded],p[expanded]),
                      average_precision_score(y[expanded],p[expanded])]
            np.testing.assert_allclose(actual[i],expected,rtol=1e-12,atol=1e-12)

    def test_all_tied_scores_match_weighted_sklearn(self):
        y=np.array([0,0,1,1,0,1]);p=np.full(6,.5)
        inverse=np.array([0,1,0,1,2,2]);counts=np.array([[3,0,1],[0,2,2]])
        actual=evaluator.weighted_metric_draws(y,p,inverse,counts)
        for i,row in enumerate(counts):
            weight=row[inverse]
            np.testing.assert_allclose(actual[i],[
                balanced_accuracy_score(y,p>=.5,sample_weight=weight),
                roc_auc_score(y,p,sample_weight=weight),
                average_precision_score(y,p,sample_weight=weight)],rtol=1e-12,atol=1e-12)

    def test_patient_draws_paired_fixed_and_do_not_use_global_rng(self):
        ids=np.array(['p1','p1','p2','p3','p3'])
        np.random.seed(72);state=np.random.get_state()
        a=evaluator.draw_patient_counts(ids);b=evaluator.draw_patient_counts(ids)
        np.testing.assert_array_equal(a[2],b[2]);self.assertEqual(a[2].shape,(2000,3))
        np.testing.assert_array_equal(a[2].sum(1),np.full(2000,3))
        after=np.random.get_state();np.testing.assert_array_equal(state[1],after[1])

    def test_native_backend_setter_handles_replacement_blocks(self):
        native=lambda:SimpleNamespace(attn=SimpleNamespace(attention_backend='manual'))
        model=SimpleNamespace(blocks=[native() for _ in range(10)]+[object(),object()])
        self.assertEqual(evaluator.set_retained_sdpa(model),10)
        self.assertTrue(all(b.attn.attention_backend=='sdpa' for b in model.blocks[:10]))

    def test_recording_supplement_uses_mean_and_rejects_inconsistent_labels(self):
        ids={'recording_ids':np.array(['a','a','b','b']), 'labels':np.array([0,0,1,1])}
        result=evaluator.recording_metrics(ids,np.array([.1,.4,.6,.9]))
        self.assertEqual(result['metrics']['balanced_accuracy'],1.)
        ids['labels'][1]=1
        with self.assertRaises(ValueError):evaluator.recording_metrics(ids,np.array([.1,.4,.6,.9]))

    def test_preparation_uses_original_registry_and_never_reads_EEG(self):
        import export_recording_probabilities as exporter
        with tempfile.TemporaryDirectory() as d:
            base=Path(d).resolve();training=base/'training';training.mkdir()
            repo=base/'repo';repo.mkdir();data=base/'data';data.mkdir()
            native=repo/'modeling_finetune.py';native.write_text('PRIVATE CPU FIXTURE',encoding='utf-8')
            code=base/'control.py';code.write_text('PRIVATE CPU FIXTURE',encoding='utf-8')
            protocol=base/'protocol.json';protocol.write_text('{"private_fixture":true}',encoding='utf-8')
            protocol_sha=evaluator.canonical_hash(evaluator.read(protocol))
            manifest=data/'tuab_manifest.json';manifest.write_text('{"files":[]}',encoding='utf-8')
            inventories={}
            for split,n,patients,records in [('val',72180,416,526),('test',36945,253,276)]:
                files=[f'{split}_{i:06d}.pkl' for i in range(n)]
                windows=[{'filename':files[i],'patient_id':f'P{i%patients:05d}',
                    'recording_id':f'R{i%records:05d}','segment_index':i,'label':i%2} for i in range(n)]
                inventories[split]=(files,windows,{})
            original=base/'original.json'
            original.write_text(json.dumps({'manifest_sha256':evaluator.digest(manifest),
                'dataset_splits':{s:{'sample_count':len(inventories[s][0]),
                    'file_list_sha256':exporter.file_hash(inventories[s][0])} for s in evaluator.SPLITS}}),encoding='utf-8')
            outer_plan=training/'ablation-plan.json';outer_plan.write_text('{}',encoding='utf-8')
            outer_report=training/'ablation-results.json';outer_report.write_text(
                '{"complete":true,"resources_complete":true}',encoding='utf-8')
            rows=rows_for(training)
            for row in rows:
                row.update(source_registry=str(original),source_registry_sha256=evaluator.digest(original))
            registry={'complete':True,'frozen':True,'resources_complete':True,'models':rows,
                'source_registry':{'path':str(original),'sha256':evaluator.digest(original)},
                'ablation_plan':{'path':str(outer_plan),'sha256':evaluator.digest(outer_plan)},
                'ablation_report':{'path':str(outer_report),'sha256':evaluator.digest(outer_report)},
                'native_code_sha256':{'modeling_finetune.py':evaluator.digest(native)},
                'code_sha256':{str(code):evaluator.digest(code)},'source_files_sha256':{},
                'protocol':{'path':str(protocol),'canonical_sha256':protocol_sha}}
            path=training/'selected-models-registry.json';path.write_text(json.dumps(registry),encoding='utf-8')
            calls=[]
            def reconstruct(row,registry_path):
                self.assertEqual(registry_path,original);calls.append((row['seed'],row['mode']))
                parameter=SimpleNamespace(device=SimpleNamespace(type='cpu'),numel=lambda:100)
                model=SimpleNamespace(parameters=lambda:iter([parameter]),blocks=[object()]*12)
                return model,{'private_CPU_fixture':True}
            trainer=SimpleNamespace(__file__=str(HERE/'run_tuab_replacement_ablation.py'),
                reconstruct_selected_model=reconstruct)
            args=SimpleNamespace(registry=path,repo=repo,data_root=data,output=base/'evaluation')
            with patch.object(evaluator,'EXPECTED_PROTOCOL',protocol_sha), \
                 patch.object(exporter,'inventory',side_effect=lambda dr,m,s:inventories[s]), \
                 patch.object(exporter,'check_alignment',side_effect=AssertionError('EEG array access forbidden')), \
                 patch.dict(sys.modules,{evaluator.TRAINER_MODULE:trainer}):
                plan=evaluator.prepare(args)
            self.assertEqual(len(calls),18)
            self.assertFalse(plan['preparation_TEST_EEG_arrays_opened'])
            self.assertEqual(plan['original_source_registry'],str(original))
            self.assertEqual(plan['batch_size'],128)
            self.assertIn(str(native),plan['protected_artifacts_sha256'])


if __name__=='__main__':unittest.main()
