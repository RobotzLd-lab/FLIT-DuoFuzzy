"""Native global-panel parsing and safe continuation semantics."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from ddpg_training.src.agent import Agent
from ddpg_training.src.common import panels
from ddpg_training.src.common import config
from ddpg_training.src.native_evaluation import merge_patch, parse_csv
from ddpg_training.src.optimization import curve_review, expand_K


class NativeOptimizationTests(unittest.TestCase):
    def test_expanded_action_migration_preserves_physical_Q_and_parent_policy(self):
        torch.set_num_threads(1)
        old=config(); old['learning']['replay_capacity_each']=64
        seeds=panels(old,615)
        original=Agent('K',old,seeds['streams'])
        rng=np.random.default_rng(198)
        for _ in range(64):
            row={'action':float(rng.uniform(3,15)),'reward':.1,'done':False,
                 'discount':.999,'dt':.01,'successful_followup':True}
            original.replay.add(rng.random(9,dtype=np.float32),row,rng.random(9,dtype=np.float32))
        cfg=copy.deepcopy(old);cfg['network']['tsk_K']=[1,8,15]
        migrated=Agent('K',cfg,seeds['streams']);migrated.restore(original.checkpoint())
        result=expand_K(migrated,[3,9,15],[1,8,15])
        self.assertLess(result['critic_max_physical_Q_error'],1e-6)
        self.assertLess(result['actor_max_physical_action_error'],.05)
        self.assertEqual(migrated.replay.size,64)
        self.assertEqual(migrated.actor.consequents.tolist(),[1,8,15])
        self.assertEqual(migrated.critic.low,1)

    def test_defaults_merge_preserves_profile_and_applies_explicit_override(self):
        defaults={'context':{'PA8':{'dimensions':8,'maxTime':.6}},'obsolete':True}
        patch={'context':{'PA8':{'maxTime':.8}},'obsolete':None}
        self.assertEqual(merge_patch(defaults,patch),{'context':{'PA8':{'dimensions':8,'maxTime':.8}}})
        self.assertEqual(defaults['context']['PA8']['maxTime'],.6)

    def test_native_csv_keeps_failed_runs_and_rejects_partial_population(self):
        cfg=config()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'native.csv'
            path.write_text('default_FLITSTAR, 0, .1, .6\ndefault_FLITSTAR, inf, 2, 1\n'
                            'default_FLITSTAR, 0, .6\ndefault_FLITSTAR, inf, inf\n')
            result=parse_csv(path,cfg,2,('FLIT',))['FLIT']
            self.assertEqual(result['successes'],1)
            self.assertIsNone(result['final_cost_median'])
            self.assertIsNone(result['runs'][1]['first_solution_seconds'])
            with self.assertRaises(RuntimeError): parse_csv(path,cfg,3,('FLIT',))

    def test_numeric_speed_pass_does_not_hide_bad_terminal_cost(self):
        m={k:{'runs':[{'events':[(.01,1.)]}]*100,'successes':100,
              'initial_cost_median':1.,'final_cost_median':1.} for k in ('FLIT','FIT','EIT')}
        m['comparison']={k:{'status':'point_estimate_target_met'} for k in ('FIT','EIT')}
        self.assertTrue(curve_review(m,config())['quantitative_and_cost_guards_pass'])
        m['FLIT']['final_cost_median']=1.1
        self.assertFalse(curve_review(m,config())['quantitative_and_cost_guards_pass'])


if __name__=='__main__': unittest.main()
