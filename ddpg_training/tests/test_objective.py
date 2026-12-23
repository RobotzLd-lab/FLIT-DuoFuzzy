"""Ordered-event credit, finite-horizon returns and independent reference checks."""
import math
from pathlib import Path
import random
import sys
import unittest

from ddpg_training.src.common import config
from ddpg_training.src import objective

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'review'))
from trajectory_review import score as reference_score


class ObjectiveTests(unittest.TestCase):
    def setUp(self): self.cfg=config()

    def test_agrees_with_independent_analytic_reference_on_random_trajectories(self):
        rng=random.Random(91)
        for _ in range(100):
            times=sorted(rng.uniform(.001,.599) for _ in range(rng.randrange(6)))
            costs=sorted((rng.uniform(.6,2.5) for _ in times),reverse=True)
            pairs=list(zip(times,costs))
            rows=[{'time':t,'cost':c,'seq':i} for i,(t,c) in enumerate(pairs)]
            self.assertAlmostEqual(objective.score(rows,self.cfg),reference_score(pairs,self.cfg),places=12)

    def test_same_timestamp_uses_sequence_for_first_solution_credit(self):
        events=[{'time':.2,'cost':1.,'seq':10}]
        before=objective.reward_interval(events,(.2,9),(.6,math.inf),self.cfg,True)
        after=objective.reward_interval(events,(.2,11),(.6,math.inf),self.cfg,True)
        self.assertAlmostEqual(before-after,1.0)

    def test_terminal_failure_and_no_fake_action(self):
        self.assertAlmostEqual(objective.score([],self.cfg),-.99)
        result={'trace':[],'solutions':[],'valid':True,'B_calls':0,'K_calls':0}
        self.assertEqual(objective.transitions(result,self.cfg),{'B':[],'K':[]})

    def test_initial_batch_solution_does_not_reward_later_B_retroactively(self):
        result={'valid':True,'B_calls':1,'K_calls':0,
            'solutions':[{'time':.1,'cost':1.,'seq':1}],
            'trace':[{'time':.2,'seq':2,'kind':'B','action':110,'observation':[.2,.2,.5]}]}
        row=objective.transitions(result,self.cfg)['B'][0]
        events=objective.solutions(result['solutions'],self.cfg)
        self.assertAlmostEqual(row['reward'],objective.reward_interval(events,(.2,2),(.6,math.inf),self.cfg,True))
        self.assertTrue(row['done']); self.assertTrue(row['successful_followup'])
        self.assertLess(row['reward'],2.)

    def test_arbitrary_action_partition_preserves_total_discounted_return(self):
        events=[{'time':.1,'cost':2.,'seq':10},{'time':.3,'cost':1.,'seq':30}]
        cuts=[(0.,0),(.1,9),(.1,11),(.25,20),(.6,math.inf)]
        total=sum(objective.discount(a[0],self.cfg)*objective.reward_interval(events,a,b,self.cfg,b==cuts[-1])
                  for a,b in zip(cuts,cuts[1:]))
        self.assertAlmostEqual(total,objective.score(events,self.cfg),places=12)

    def test_late_solution_and_duplicate_solution_do_not_multiply_reward(self):
        events=[{'time':.1,'cost':1.,'seq':1}]
        extra=events+[{'time':.2,'cost':1.,'seq':2},{'time':.61,'cost':.6,'seq':3}]
        self.assertEqual(objective.score(events,self.cfg),objective.score(extra,self.cfg))


if __name__=='__main__': unittest.main()
