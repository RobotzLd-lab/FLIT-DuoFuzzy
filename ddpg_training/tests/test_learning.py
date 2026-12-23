"""Synthetic gradient/PER/recovery checks; never run a planning episode."""
import copy
import unittest
import numpy as np
import torch

from ddpg_training.src.agent import Agent
from ddpg_training.src.common import config, panels
from ddpg_training.src.replay import Replay


def row(i=0, terminal=False):
    return {'action':110.,'reward':.5,'done':terminal,'discount':.995,'dt':.3,'successful_followup':True}


class ReplayTests(unittest.TestCase):
    def test_current_maximum_and_duplicate_error_updates(self):
        replay=Replay(7,42)
        for _ in range(7): replay.add(np.zeros(9),row(),np.ones(9))
        replay.update([0,0,1], [3.,9.,2.])
        self.assertAlmostEqual(replay.maximum[1],9.000001)
        replay.update([0],[.1])
        self.assertAlmostEqual(replay.maximum[1],2.000001)
        replay.add(np.zeros(9),row(),np.ones(9))
        self.assertAlmostEqual(replay.maximum[replay.base],2.000001)

    def test_sampling_probabilities_and_self_normalized_weights(self):
        replay=Replay(7,2)
        for _ in range(7): replay.add(np.zeros(9),row(),np.ones(9))
        replay.update(range(7),range(1,8))
        counts=np.zeros(7)
        for _ in range(500):
            indices,_,w,info=replay.sample(64,1)
            counts+=np.bincount(indices,minlength=7)
            p=replay.sum[replay.base+indices]/replay.sum[1]
            expected=(7*p)**-1; expected/=expected.sum()
            np.testing.assert_allclose(w[:,0],expected,rtol=1e-12)
            self.assertLessEqual(info['IS_effective_sample_size'],64+1e-10)
        expected=(np.arange(1,8)+1e-6)**.6; expected/=expected.sum()
        np.testing.assert_allclose(counts/counts.sum(),expected,atol=.003)

    def test_fifo_restore_preserves_sampling_stream_and_inactive_leaves(self):
        replay=Replay(7,11)
        for i in range(12): replay.add(np.full(9,i),row(i),np.zeros(9))
        replay.update(range(7),[1,3,2,8,4,7,2])
        saved=replay.checkpoint(); other=Replay(7,99); other.restore(saved)
        for _ in range(4):
            left,_,lw,_=replay.sample(64,.7); right,_,rw,_=other.sample(64,.7)
            np.testing.assert_array_equal(left,right); np.testing.assert_array_equal(lw,rw)
        np.testing.assert_array_equal(replay.data['state'][:7],other.data['state'][:7])


class GradientTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg=config(); self.cfg['learning']['replay_capacity_each']=128
        self.seeds=panels(self.cfg,12345)
        self.agent=Agent('B',self.cfg,self.seeds['streams'])
        rng=np.random.default_rng(12)
        for _ in range(80):
            self.agent.replay.add(rng.random(9,dtype=np.float32),row(terminal=True),rng.random(9,dtype=np.float32))

    def test_independent_parameters_and_targets(self):
        other=Agent('K',self.cfg,self.seeds['streams'])
        groups=[self.agent.actor,self.agent.critic,self.agent.target_actor,self.agent.target_critic,
                other.actor,other.critic,other.target_actor,other.target_critic]
        addresses=[{p.data_ptr() for p in g.parameters()} for g in groups]
        for i,a in enumerate(addresses):
            for b in addresses[i+1:]: self.assertFalse(a&b)
        for p,t in zip(self.agent.actor.parameters(),self.agent.target_actor.parameters()):
            torch.testing.assert_close(p,t,rtol=0,atol=0)

    def test_actual_update_and_target_soft_update(self):
        old_target=[p.detach().clone() for p in self.agent.target_actor.parameters()]
        old_actor=[p.detach().clone() for p in self.agent.actor.parameters()]
        info=self.agent.update(129)
        self.assertGreater(info['actor_parameter_change'],0)
        self.assertTrue(any(not torch.equal(old,p) for old,p in zip(old_actor,self.agent.actor.parameters())))
        tau=self.cfg['learning']['tau']
        for old,new,target in zip(old_target,self.agent.actor.parameters(),self.agent.target_actor.parameters()):
            torch.testing.assert_close(target,torch.lerp(old,new,tau),rtol=1e-6,atol=1e-8)
        self.assertEqual(self.agent.target_actor.head[-1].weight.grad,None)
        self.assertTrue(all(p.requires_grad for p in self.agent.critic.parameters()))

    def test_inherited_actor_is_held_while_new_critic_warms_up(self):
        self.cfg['learning']['actor_warmup_updates_each']={'B':1}
        before=[p.detach().clone() for p in self.agent.actor.parameters()]
        result=self.agent.update(129)
        self.assertTrue(result['actor_frozen_for_critic_warmup'])
        for old,current in zip(before,self.agent.actor.parameters()):
            torch.testing.assert_close(old,current,rtol=0,atol=0)
        result=self.agent.update(130)
        self.assertFalse(result['actor_frozen_for_critic_warmup'])
        self.assertGreater(result['actor_parameter_change'],0)

    def test_terminal_mask_rejects_a_large_bootstrap(self):
        # Replace only target parameters: terminal rewards must not include this 1000.
        with torch.no_grad():
            self.agent.target_critic.head[-1].weight.zero_(); self.agent.target_critic.head[-1].bias.fill_(1000)
        info=self.agent.update(129)
        self.assertAlmostEqual(info['target_mean'],.5)
        self.assertAlmostEqual(info['target_abs_max'],.5)

    def test_actor_gradient_moves_towards_larger_action_for_increasing_Q(self):
        state=torch.from_numpy(self.agent.replay.data['state'][:64])
        with torch.no_grad(): before=float(self.agent.actor(state).mean())
        # Known analytic Critic Q(s,a)=a makes the desired gradient direction unambiguous.
        loss=-self.agent.actor(state).mean()
        self.agent._step(loss,self.agent.actor,self.agent.actor_optimizer)
        with torch.no_grad(): after=float(self.agent.actor(state).mean())
        self.assertGreater(after,before)

    def test_constant_critic_is_stopped_even_when_Q_is_finite(self):
        with torch.no_grad():
            for p in self.agent.critic.parameters(): p.zero_()
            self.agent.critic.head[-1].bias.fill_(.25)
        for count in (1,2):
            result=self.agent.monitor()
            self.assertEqual(result['consecutive_flat_action_checks'],count)
            self.assertEqual(result['counterfactual_Q_span_max'],0)
        restored=Agent('B',self.cfg,self.seeds['streams'])
        restored.restore(self.agent.checkpoint())
        with self.assertRaisesRegex(RuntimeError,'lost action dependence'):
            restored.monitor()

    def test_stationary_policy_gradient_is_not_mistaken_for_constant_Q(self):
        class QuadraticCritic(torch.nn.Module):
            def forward(self,state,action):
                return ((action-20)/180-.5).square()
        with torch.no_grad():
            self.agent.actor.head[-1].weight.zero_()
            self.agent.actor.head[-1].bias.zero_()
        self.agent.critic=QuadraticCritic()
        for _ in range(4):
            result=self.agent.monitor()
            self.assertLess(result['normalized_action_gradient_abs_max'],1e-6)
            self.assertGreater(result['counterfactual_Q_span_max'],.2)
            self.assertEqual(result['consecutive_flat_action_checks'],0)

    def test_resume_recovers_next_noise_replay_and_optimizer_update(self):
        self.agent.update(129)
        saved=copy.deepcopy(self.agent.checkpoint())
        clone=Agent('B',self.cfg,self.seeds['streams']); clone.restore(saved)
        a=self.agent.action([.2,.3,.4],130); b=clone.action([.2,.3,.4],130)
        self.assertEqual(a,b)
        first=self.agent.update(130); second=clone.update(130)
        self.assertEqual(first,second)
        for p,q in zip(self.agent.actor.parameters(),clone.actor.parameters()):
            torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_warmup_quotas_and_success_gate(self):
        self.cfg['learning']['minimum_replay_each']=64
        self.assertEqual(self.agent.quota(128,100),0)
        self.assertEqual(self.agent.quota(129,100),8)
        k=Agent('K',self.cfg,self.seeds['streams'])
        k.replay.size=64; k.replay.successful=1
        self.assertEqual(k.quota(129,31),0)
        self.assertEqual(k.quota(130,1),1)
        self.assertEqual(k.quota(131,3201),32)
        self.assertEqual(k.carry,1)
        k.replay.successful=0
        with self.assertRaises(RuntimeError): k.quota(132,1)


if __name__=='__main__': unittest.main()
