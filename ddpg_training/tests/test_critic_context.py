import copy
import unittest
import numpy as np
import torch
from torch import nn
from ddpg_training.src.agent import Agent, ContextCritic
from ddpg_training.src.common import config,panels
from ddpg_training.src.objective import critic_context,n_step,with_monte_carlo_returns


class CriticContextTests(unittest.TestCase):
    def test_critic_distinguishes_time_without_changing_actor_input(self):
        critic=ContextCritic(1,15)
        with torch.no_grad():
            for p in critic.parameters():p.zero_()
            critic.head[0].weight[0,-2]=1
            for layer in list(critic.head)[1:]:
                if isinstance(layer,nn.Linear):layer.weight[0,0]=1
        values=critic(torch.zeros(2,9),torch.full((2,1),3.),torch.tensor([[.2,.4],[.8,.4]]))
        torch.testing.assert_close(values[:,0],torch.tensor([.2,.8]))

    def test_context_uses_real_clock_and_retained_random_sample_count(self):
        cfg=config();ctx=critic_context({'time':.3,'statistics':[200,5,.6,1,202]},cfg)
        self.assertAlmostEqual(ctx[0],.5)
        self.assertAlmostEqual(ctx[1],np.log(200)/np.log(100000))
        with self.assertRaises(ValueError):critic_context({'time':.3},cfg)

    def test_mc_return_and_n_step_endpoint_are_separate(self):
        rows=[dict(reward=1.,discount=.5,done=i==2,dt=.1,action=3.,observation=[0,0,1],
            next_observation=[0,0,1],successful_followup=True,
            critic_context=[1-i*.1,.4],next_critic_context=[.9-i*.1,.4]) for i in range(3)]
        result=n_step(with_monte_carlo_returns(rows),2)
        self.assertEqual(result[0]['reward'],1.5)
        self.assertEqual(result[0]['monte_carlo_return'],1.75)
        self.assertEqual(result[0]['next_critic_context'],rows[1]['next_critic_context'])
        self.assertNotIn('monte_carlo_return',rows[0])

    def test_context_mc_and_anchor_survive_optimizer_roundtrip(self):
        torch.set_num_threads(1)
        cfg=config();cfg['learning'].update(replay_capacity_each=128,
            critic_context=['remaining_fraction','log_q_fraction'],critic_monte_carlo_weight=1.,
            actor_anchor_weight_each={'B':.1})
        seeds=panels(cfg,991);agent=Agent('B',cfg,seeds['streams'])
        rng=np.random.default_rng(27)
        for _ in range(80):
            row=dict(action=110.,reward=.5,discount=.995,done=True,dt=.1,successful_followup=True,
                critic_context=[.5,.4],next_critic_context=[0,0],monte_carlo_return=.5)
            agent.replay.add(rng.random(9,dtype=np.float32),row,rng.random(9,dtype=np.float32))
        result=agent.update(129);self.assertAlmostEqual(result['target_mean'],.5)
        clone=Agent('B',cfg,seeds['streams']);clone.restore(copy.deepcopy(agent.checkpoint()))
        self.assertEqual(agent.update(130),clone.update(130))
        self.assertTrue(all(not p.requires_grad for p in clone.anchor_actor.parameters()))
        torch.testing.assert_close(agent.anchor_actor.head[-1].weight,clone.anchor_actor.head[-1].weight)

    def test_mc_blend_does_not_bootstrap_a_terminal_action(self):
        cfg=config();cfg['learning']['critic_monte_carlo_weight']=1.
        agent=Agent('B',cfg,panels(cfg,15)['streams'])
        batch={k:torch.tensor([[v]]) for k,v in dict(reward=1.,discount=.5,done=1.,monte_carlo_return=1.).items()}
        self.assertEqual(float(agent.blend_target(batch,torch.tensor([[1000.]]))),1.)


if __name__=='__main__':unittest.main()
