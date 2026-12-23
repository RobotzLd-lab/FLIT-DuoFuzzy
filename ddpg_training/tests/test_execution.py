"""Native unit conversion and synthetic trainer orchestration (no planner runs)."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ddpg_training.src import evaluation, training
from ddpg_training.src.common import BUILD, config, run_json, write


def metric(count=4,time=.1,cost=1.):
    return {'runs':[{'first_solution_seconds':time,'initial_cost':cost,'final_cost':cost,
                     'events':[(time,cost)],'J':2.0} for _ in range(count)],
            'successes':count,'mean_J':2.,'initial_cost_median':cost,'final_cost_median':cost}


class SelectionTests(unittest.TestCase):
    def test_success_priority_and_baseline_comparison_are_not_replaced_by_J(self):
        cfg=config(); reliable=metric(); fast=metric(time=.01,cost=.8)
        fast['runs'][0].update(first_solution_seconds=None,events=[],initial_cost=None,final_cost=None)
        fast['successes']=3; fast['mean_J']=3.
        c=[{'episode':256,'table':'a','checkpoint':'a.pt','metrics':reliable},
           {'episode':512,'table':'b','checkpoint':'b.pt','metrics':fast}]
        selected=evaluation.select(c,{'FIT':metric(time=.2),'EIT':metric(time=.2)},cfg)
        self.assertEqual(selected['episode'],256)

    def test_full_curve_dominance_and_quantile_target(self):
        cfg=config(); slow=metric(time=.2,cost=1.2); fast=metric(time=.1,cost=1.)
        self.assertTrue(evaluation.dominates(fast,slow,.6))
        c=[{'episode':256,'table':'a','checkpoint':'a.pt','metrics':slow},
           {'episode':512,'table':'b','checkpoint':'b.pt','metrics':fast}]
        selected=evaluation.select(c,{'FIT':metric(time=.15),'EIT':metric(time=.2)},cfg)
        self.assertEqual(selected['pareto_remaining_episodes'],[512])
        self.assertEqual(selected['speed_vs_FIT']['status'],'point_estimate_target_met')


class ExecutionTests(unittest.TestCase):
    def test_native_nanosecond_and_mixed_duration_serialization(self):
        values=run_json([BUILD/'paper_training_worker','--clock-test'])
        self.assertAlmostEqual(values['nanoseconds_as_seconds'],.6)
        self.assertAlmostEqual(values['mixed_duration_as_seconds'],.6)

    def test_synthetic_training_entry_checkpoint_selection_and_resume(self):
        # Two synthetic episodes exercise the user entry's file/state flow.
        # No native program, actual planning data, or production run is used.
        cfg=config(); cfg['experiment']['training_episodes_max']=2
        cfg['experiment']['development_seeds']=4; cfg['experiment']['independent_test_seeds']=4
        cfg['experiment']['checkpoint_and_eval_every']=2; cfg['learning']['replay_capacity_each']=128
        cfg['learning']['warmup_episodes']=0; cfg['learning']['minimum_replay_each']=64
        calls=[]
        def fake_episode(cfg,seed,agents,ep,*args,**kwargs):
            calls.append(ep)
            trace=[]
            for i in range(128):
                kind='B' if i%2==0 else 'K'
                trace.append({'kind':kind,'time':.001+.003*i,'seq':i+1,
                              'observation':[.2,.3,.7],'action':110 if kind=='B' else 9})
            return {'seed':seed,'time':.6,'wall_seconds':.6,'observation_seconds':0.,'modeled_lookup_seconds':0.,
                    'valid':True,'trace':trace,'solutions':[{'time':.5,'cost':1.,'seq':129}],
                    'B_calls':64,'K_calls':64}
        def fake_export(path,*args,**kwargs):
            Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_bytes(b'SYNTHETIC TEST ONLY')
        def fake_eval(cfg,frozen,seeds,table,directory,agents=None,algorithms=('FLIT',),**kwargs):
            path=Path(directory)/'results.json'
            if path.exists(): return json.loads(path.read_text())
            result={k:metric(len(seeds)) for k in algorithms}
            write(path,result); return result
        with tempfile.TemporaryDirectory(prefix='ddpg_synthetic_entry_') as temp:
            root=Path(temp); (root/'build').mkdir(); (root/'build/readiness.json').write_text('{}')
            calibration={'B_lookup_seconds':1e-7,'K_lookup_seconds':1e-7}
            with patch.object(training,'require_ready',return_value=({},calibration)), \
                 patch.object(training,'config',return_value=copy.deepcopy(cfg)), \
                 patch.object(training,'identity',return_value={'synthetic':'test'}), \
                 patch.object(training,'BUILD',root/'build'), \
                 patch.object(training,'_cached_evaluate',side_effect=fake_eval), \
                 patch.object(training.runtime,'episode',side_effect=fake_episode), \
                 patch.object(training.tables,'export',side_effect=fake_export), \
                 patch.object(training.tables,'constant',side_effect=fake_export), \
                 patch.object(training.tables,'validate',return_value={'synthetic':True}):
                run=training.train(root/'run')
                self.assertEqual(calls,[1,2])
                complete=json.loads((run/'complete.json').read_text())
                self.assertEqual(complete['completed_training_episodes'],2)
                self.assertTrue((run/'selected.json').exists())
                training.train(resume=run)
                self.assertEqual(calls,[1,2])  # resume never re-plans completed episodes
                # Simulate a missing later full checkpoint: committed trajectories
                # and actual synthetic-gradient results must recover from ep0.
                (run/'checkpoints/ep000002.pt').unlink()
                training.train(resume=run)
                self.assertEqual(calls,[1,2])


if __name__=='__main__': unittest.main()
