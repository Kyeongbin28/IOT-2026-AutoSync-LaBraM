"""Small CPU guards for the publication report; no models or EEG are loaded."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import report_tuab_replacement_paper as report


class PaperReportTests(unittest.TestCase):
    def test_metric_replay_includes_quantized_ties(self):
        y = np.array([0,1,0,1])
        p = np.array([.25,.5,.5,.75])
        m = report.metrics(y,p)
        self.assertEqual(m['confusion'],[[1,1],[0,2]])
        self.assertEqual(m['balanced_accuracy'],.75)
        self.assertEqual(m['roc_auc'],.875)
        self.assertAlmostEqual(m['average_precision'],5/6)

    def test_all_six_methods_and_source_parents_are_required(self):
        rows = [{'seed':s,'mode':m} for s in report.SEEDS for m in report.MODES]
        self.assertEqual(len(report.freeze_keys(rows)),18)
        with self.assertRaises(ValueError):report.freeze_keys(rows[:-1])
        with self.assertRaises(ValueError):report.freeze_keys(rows+[rows[0]])

    def test_timing_uses_median_and_keeps_within_source_IQR_separate(self):
        values = [1.,2.,3.,100.]
        rows = [{k:x for k in report.TIMING} for x in values]
        result = report.timing_summary(rows)
        self.assertEqual(result['wall_ms_median'],2.5)
        self.assertEqual(result['trials'],4)
        self.assertEqual(result['wall_ms_q25'],1.75)
        self.assertEqual(result['wall_ms_q75'],27.25)

    def test_nonfinite_probabilities_and_costs_fail_closed(self):
        with self.assertRaises(ValueError):report.metrics(np.array([0,1]),np.array([.2,np.nan]))
        with self.assertRaises(ValueError):report.timing_summary([{k:float('nan') for k in report.TIMING}])

    def test_remote_artifact_mapping_cannot_escape_downloaded_evidence(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name);(root/'sub').mkdir();(root/'sub'/'report.json').write_text('{}')
            p = report.local_artifact('/workspace/run/sub/report.json','/workspace/run',root)
            self.assertEqual(p,(root/'sub'/'report.json').resolve())
            for bad in ['/workspace/other/report.json','/workspace/run/../secret.json']:
                with self.assertRaises(ValueError):report.local_artifact(bad,'/workspace/run',root)

    def test_fixture_is_rejected_before_any_scientific_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name);training=root/'training';evaluation=root/'evaluation'
            training.mkdir();evaluation.mkdir()
            for p in [training/'selected-models-registry.json',training/'ablation-plan.json',
                      training/'ablation-results.json',evaluation/'evaluation-plan.json',
                      evaluation/'evaluation-results.json']:
                p.write_text(json.dumps({'execution_fixture':True}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'not_fixture'):
                report.audit(training,evaluation)


if __name__ == '__main__':
    unittest.main()
