import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from anomaly_detection import OnlineDetectors, calibration_diagnostics
from detectors_v3 import CumulativeZScore, DetectorsV3, OIFAdapter, vector
from frozen_rule_detector import FrozenRuleDetector
from exp_frozen_protocol import frozen_creditcard
from exp_v3 import (Job, load_protocol, plan, worker, verify_run, supervise, run_batch,
                    protocol_signature)
from experiment_io import save, read_json
from metrics_v3 import summarize
from analyze_v3 import contrasts


class V3Tests(unittest.TestCase):
    def setUp(self):
        self.p = load_protocol()

    def test_welford_and_score_against_numpy(self):
        for data in (np.random.default_rng(42).normal(size=(100, 3)),
                     np.ones((100, 3)), 1 + np.random.default_rng(1).normal(0, 1e-10, (100, 3))):
            model = CumulativeZScore(3)
            for x in data:
                model.learn(x)
            np.testing.assert_allclose(model.mean, data.mean(axis=0), atol=1e-14)
            np.testing.assert_allclose(model.m2/99, data.var(axis=0, ddof=1), atol=1e-14)
            expected = np.max(np.abs(data[0]-data.mean(axis=0))/np.maximum(data.std(axis=0,ddof=1),1e-8))
            self.assertAlmostEqual(model.score(data[0]), expected, places=6)
            before=(model.n, model.mean.copy(), model.m2.copy())
            model.score(data[0]); model.score(data[0])
            self.assertEqual(model.n,before[0]); np.testing.assert_array_equal(model.mean,before[1]); np.testing.assert_array_equal(model.m2,before[2])

    def test_zero_variance_and_validation(self):
        m=CumulativeZScore(2)
        with self.assertRaises(ValueError): m.score([0,0])
        m.learn([1,1]); m.learn([1,1])
        self.assertEqual(m.score([1,1]),0)
        self.assertEqual(m.score([2,1]),1e8)
        for x in ([1], [1,np.nan], [[1,2]]):
            with self.assertRaises(ValueError): m.learn(x)

    def test_calibration_updates_and_score_before_train(self):
        d=DetectorsV3(['a','b'],'zscore',1,self.p['models'])
        d.warm_up(np.array([[0.,0.],[1.,1.]]))
        before=copy.deepcopy(d.adapter)
        cal=d.process(np.array([[2.,2.],[3.,3.]]))
        self.assertAlmostEqual(cal.zscore.iloc[0],before.score([2,2]))
        self.assertEqual(d.updates,4)
        threshold=calibration_diagnostics(cal[['zscore']])['zscore']['threshold']
        thresholds={'zscore':threshold}
        result=d.process(np.array([[100.,100.],[0.,0.]]), thresholds)
        self.assertEqual(d.updates,6); self.assertEqual(thresholds,{'zscore':threshold})
        np.testing.assert_array_equal(result.zscore_alert, result.zscore > threshold)

    def test_original_scores_unchanged(self):
        data=np.random.default_rng(7).uniform(size=(280,2))
        for model in ('unimneuron','hst'):
            cfg=(dict(self.p['models']['unimneuron']['kwargs'],n_features=2,random_state=11),dict(self.p['models']['hst'],seed=11))
            old=OnlineDetectors(['a','b'],model,11,configs=cfg,rule_detector=FrozenRuleDetector)
            new=DetectorsV3(['a','b'],model,11,self.p['models'])
            old.warm_up(data[:250]);new.warm_up(data[:250])
            a=old.process(data[250:]);b=new.process(data[250:])
            for score in old.scorers: np.testing.assert_array_equal(a[score],b[score])
            self.assertEqual(new.updates,len(data))

    def test_future_and_test_labels_do_not_change_preprocessing_or_scores(self):
        from creditcard_data import FEATURES
        rng=np.random.default_rng(3)
        frame=pd.DataFrame(rng.uniform(size=(30,len(FEATURES))),columns=FEATURES)
        frame['Class']=0; frame['Time']=np.arange(30); frame['original_row']=np.arange(30)
        spec=dict(self.p['creditcard'],warmup_rows=10,calibration_rows=10)
        a=frozen_creditcard((frame,{'sha256':'test'}),spec)
        changed=frame.copy();changed.loc[25:,FEATURES]=100;changed.loc[20:,'Class']=1
        b=frozen_creditcard((changed,{'sha256':'test'}),spec)
        self.assertEqual(a.config,b.config)
        np.testing.assert_array_equal(a.calibration,b.calibration)
        scores=[]
        for stream in (a,b):
            d=DetectorsV3(FEATURES,'zscore',1,self.p['models']);d.warm_up(stream.warmup);d.process(stream.calibration)
            scores.append(d.process(stream.test).zscore)
        np.testing.assert_array_equal(scores[0][:5],scores[1][:5])
        labels_only=frame.copy();labels_only.loc[20:,'Class']=1
        c=frozen_creditcard((labels_only,{'sha256':'test'}),spec)
        np.testing.assert_array_equal(a.test,c.test)

    def test_matrix(self):
        self.assertEqual(len(plan(self.p)),262)
        self.assertEqual(len(plan(self.p,True)),28)
        p=copy.deepcopy(self.p);p['status']='frozen';p['frozen_on']='today';p['freeze_evidence']={}
        self.assertEqual(protocol_signature(self.p),protocol_signature(p))

    def test_worker_artifacts_and_truncation(self):
        p=copy.deepcopy(self.p)
        p['synthetic'].update(warmup_rows=10,calibration_rows=20,phase_rows=30,anomalies_per_phase=3,checkpoint_test_rows=20)
        job=Job('synthetic','drift_easy',11,'zscore')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            request=folder/'request.json'
            save(request,dict(job=job.__dict__,protocol=p,folder=temp,csv='unused',pilot=True))
            worker(request)
            report=read_json(folder/'worker_result.json');report['status']='completed'
            save(folder/'summary.json',report)
            verify_run(folder,job,p,True)
            report['test_rows_processed']-=1;save(folder/'summary.json',report)
            with self.assertRaisesRegex(ValueError,'Truncated'):verify_run(folder,job,p,True)
            report['status']='incomplete';save(folder/'summary.json',report)
            with self.assertRaisesRegex(ValueError,'Incomplete'):verify_run(folder,job,p,True)

    def test_resume_rejects_identity_change(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            save(folder/'batch.json',{'identity':{'changed':True}})
            with patch('exp_v3.identity',return_value={'dataset_sha256':self.p['creditcard']['sha256']}):
                with self.assertRaisesRegex(ValueError,'identity changed'):
                    run_batch(folder,Path('unused'),pilot=True,resume=True)
            self.assertFalse((folder/'.running').exists())

    def test_resource_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            command=[sys.executable,'-c','import time; time.sleep(10)']
            r=supervise(command,folder,.1,4*1024**3,.02)
            self.assertEqual(r['limit_reason'],'time_limit')
            r=supervise(command,folder,10,1,.02)
            self.assertEqual(r['limit_reason'],'memory_limit')

    def test_undefined_metrics(self):
        rows=pd.DataFrame({'position':[1,2], 'label':[0,0], 'zscore':[0.,1.], 'zscore_alert':[0,1],
                           'zscore_score_seconds':[0.,0.], 'zscore_update_seconds':[0.,0.]})
        row=next(summarize(rows,'overall',{'zscore':('zscore',None)}))
        self.assertIsNone(row['ap']);self.assertIsNone(row['roc_auc'])

    def test_paired_contrasts(self):
        rows=[]
        for scenario in self.p['synthetic']['scenarios']:
            for method in ('activation','distance','hst','zscore','oif'):
                for seed in self.p['seeds']:
                    for scope in ('overall','transition'):
                        rows.append(dict(scenario=scenario['name'],method=method,seed=seed,scope=scope,ap=.5,false_alarm_rate=.01))
        c,pairs,indices=contrasts(pd.DataFrame(rows).sample(frac=1,random_state=1),self.p)
        self.assertEqual(len(c),35);self.assertEqual(len(pairs),350)
        np.testing.assert_array_equal(c.mean_difference,0)

    @unittest.skipUnless(importlib.util.find_spec('capymoa'), 'Optional CapyMOA backend is not installed')
    def test_oif_backend_dimensions_repeatability_and_orientation(self):
        import inspect
        from capymoa.anomaly import OnlineIsolationForest
        sig=inspect.signature(OnlineIsolationForest)
        for name,value in self.p['models']['oif'].items():
            if name not in ('num_trees','window_size'):
                self.assertEqual(sig.parameters[name].default,value)
        for dimensions in (2,29):
            features=[f'x{i}' for i in range(dimensions)]
            data=np.random.default_rng(91).normal(.5,.015,(300,dimensions))
            outputs=[]
            for _ in range(2):
                d=DetectorsV3(features,'oif',11,self.p['models'])
                d.warm_up(data)
                normal=d.adapter.score(np.full(dimensions,.5));anomaly=d.adapter.score(np.full(dimensions,.95))
                self.assertGreater(anomaly,normal)
                before=d.adapter.model.data_size
                self.assertEqual(normal,d.adapter.score(np.full(dimensions,.5)))
                self.assertEqual(before,d.adapter.model.data_size)
                outputs.append(d.process(data[:5]).oif.to_numpy())
            np.testing.assert_array_equal(*outputs)


if __name__ == '__main__':unittest.main()
