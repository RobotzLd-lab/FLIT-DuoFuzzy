"""PC4 refinement keeps the deployment Actor and resets incompatible learning."""
import copy
from pathlib import Path
import tempfile
import unittest
import torch

from ddpg_training.src import objective, pc4
from ddpg_training.src.common import BASE, config, panels, write
from ddpg_training.src.pc4_refine import initial_agents


class PC4RefinementTests(unittest.TestCase):
    def test_context_is_critic_only_and_actor_weights_inherit_exactly(self):
        cfg=config(BASE/'configs/pc4_fuzzy_ddpg_v2.json')
        agents,origin=initial_agents(cfg,panels(cfg,719100))
        parent=torch.load(origin['checkpoint'],map_location='cpu',weights_only=False)
        for k,a in agents.items():
            self.assertEqual(a.context_width,2)
            self.assertEqual(a.state([.1,.2,.3]).shape,(9,))
            pc4.assert_checkpoint_equal(a.actor.state_dict(),parent['agents'][k]['actor'])
            self.assertEqual(a.replay.size,0)
            self.assertEqual(a.updates,0)
            self.assertEqual(len(a.actor_optimizer.state),0)
            self.assertEqual(len(a.critic_optimizer.state),0)

    def test_registered_critic_context_cannot_be_silently_removed(self):
        cfg=config(BASE/'configs/pc4_fuzzy_ddpg_v2.json')
        cfg['learning'].pop('critic_context')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'changed.json';write(path,cfg)
            with self.assertRaises(ValueError):config(path)

    def test_new_reward_explicitly_values_earlier_solution_more(self):
        cfg=config(BASE/'configs/pc4_fuzzy_ddpg_v2.json')
        early=objective.score([{'time':.03,'seq':1,'cost':1.3}],cfg)
        late=objective.score([{'time':.09,'seq':1,'cost':1.3}],cfg)
        self.assertGreater(early-late,1.7)
        self.assertLessEqual(early,cfg['reward']['absolute_remaining_return_bound'])
