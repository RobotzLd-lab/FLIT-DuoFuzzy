"""Training-only reward centering preserves finite-horizon action returns."""
import copy
import unittest

from ddpg_training.src import objective
from ddpg_training.src.common import BASE, config


class PotentialTests(unittest.TestCase):
    def setUp(self):
        self.original = config(BASE/'configs/pd4_fuzzy_ddpg_v1.json')
        self.original['scene']['maxTime'] = .2
        self.original['reward'].update(distance_lower_bound=0.5, budget_seconds=.2, solved_time_weight=16.,
                                       absolute_remaining_return_bound=19.)
        self.original['learning']['discount_budget_seconds'] = .2
        self.shaped = copy.deepcopy(self.original)
        self.shaped['learning']['reward_potential'] = 'discounted_ideal_solved_time_v1'
        trace = [(0,.01,'B'), (1,.02,'K'), (2,.04,'K'), (4,.08,'B'),
                 (5,.13,'K'), (7,.18,'B')]
        self.result = {'valid':True, 'B_calls':3, 'K_calls':3,
            'solutions':[{'seq':3,'time':.06,'cost':1.2}, {'seq':6,'time':.15,'cost':.9}],
            'trace':[{'seq':seq,'time':t,'kind':kind,'action':110 if kind=='B' else 9,
                      'observation':[.01,.05,.5], 'statistics':[100,0,0,0,100]}
                     for seq,t,kind in trace]}

    def test_each_branch_return_shifts_only_by_its_initial_state_potential(self):
        for solved in (False,True):
            result = copy.deepcopy(self.result)
            if not solved:
                result['solutions'] = []
            raw = objective.transitions(result,self.original)
            centered = objective.transitions(result,self.shaped)
            for kind in ('B','K'):
                before = objective.with_monte_carlo_returns(raw[kind])
                after = objective.with_monte_carlo_returns(centered[kind])
                for a,b in zip(before,after):
                    self.assertAlmostEqual(b['monte_carlo_return'],
                        a['monte_carlo_return']-objective.training_potential(a['time'],self.shaped),places=12)
                    self.assertEqual(a['reward'],b['unshaped_reward'])
            self.assertEqual(objective.score(result['solutions'],self.original),
                             objective.score(result['solutions'],self.shaped))

    def test_n_step_bellman_target_uses_same_potential_difference(self):
        before = objective.transitions(self.result,self.original)['K']
        after = objective.transitions(self.result,self.shaped)['K']
        for a,b in zip(objective.n_step(before,2),objective.n_step(after,2)):
            end = a['time']+a['dt']
            difference = a['discount']*objective.training_potential(end,self.shaped)-objective.training_potential(a['time'],self.shaped)
            self.assertAlmostEqual(b['reward']-a['reward'],difference,places=12)

    def test_terminal_potential_is_zero_and_unknown_method_is_rejected(self):
        self.assertEqual(objective.training_potential(.2,self.shaped),0.)
        self.shaped['learning']['reward_potential'] = 'undefined'
        with self.assertRaises(ValueError):
            objective.training_potential(.1,self.shaped)


class PD4RevisionTests(unittest.TestCase):
    def test_registered_geometry_and_action_interface_are_enforced(self):
        from pathlib import Path
        import tempfile
        from ddpg_training.src.common import write
        cfg = config(BASE/'configs/pd4_fuzzy_ddpg_v2.json')
        self.assertEqual(cfg['deployment']['inference_contract'],'fuzzy_ddpg_v2')
        self.assertEqual(cfg['network']['tsk_K'],[1,8,15])
        for section,key,value in [('scene','unregistered_field',.19),
                ('scene','free_volume',.8),('scene','maxTime',.25),
                ('learning','reward_potential',None),
                ('deployment','inference_contract','fuzzy_ddpg_v1')]:
            changed = copy.deepcopy(cfg)
            changed[section][key] = value
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'changed.json'
                write(path,changed)
                with self.assertRaises(ValueError):
                    config(path)

    def test_balanced_warmup_and_per_axis_features_reach_the_controllers(self):
        import numpy as np
        import torch
        from ddpg_training.src.agent import Agent
        from ddpg_training.src.common import panels
        torch.set_num_threads(1)
        cfg = config(BASE/'configs/pd4_fuzzy_ddpg_v2.json')
        cfg['learning']['replay_capacity_each'] = 16
        streams = panels(cfg,8173)['streams']
        for kind in ('B','K'):
            agent = Agent(kind,cfg,streams)
            state = agent.state([.02,.05,.5])
            self.assertEqual(state.shape,(9,))
            np.testing.assert_allclose(state[[1,4,7]],[1,1,1],atol=1e-7)
            for episode in (1,2,64,128):
                expected = cfg['exploration']['warmup_episode_actions'][kind][episode-1]
                for _ in range(3):
                    self.assertEqual(agent.action([.02,.05,.5],episode,True),expected)
            self.assertEqual(agent.actor_optimizer.param_groups[0]['lr'],cfg['learning']['actor_lr_each'][kind])

    def test_pooled_development_uses_all_runs_instead_of_averaging_gains(self):
        from ddpg_training.src.pd4_v2 import pool_development
        cfg = config(BASE/'configs/pd4_fuzzy_ddpg_v2.json')
        panels = []
        for i,values in enumerate([{'FLIT':[.01,.02],'FIT':[.02,.04],'EIT':[.04,.08]},
                                   {'FLIT':[.1,.12],'FIT':[.11,.13],'EIT':[.12,.16]}]):
            panel = {'identity':{'panel':i}}
            for kind,times in values.items():
                panel[kind] = {'runs':[{'first_solution_seconds':t,'initial_cost':1.,
                    'final_cost':.8,'events':[[t,1.]],'J':1.} for t in times]}
            panels.append(panel)
        result = pool_development(panels,cfg)
        self.assertEqual(len(result['FLIT']['runs']),4)
        self.assertEqual(result['FLIT']['successes'],4)
        self.assertAlmostEqual(result['comparison']['FIT']['time_reductions'][0],.5)
        self.assertAlmostEqual(result['comparison']['FIT']['time_reductions'][-1],1-.12/.13)
