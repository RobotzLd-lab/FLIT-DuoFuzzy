import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

from ddpg_training.src.common import BASE,read
from ddpg_training.src.training import process_episode

class Collector:
    def __init__(self):
        self.replay=SimpleNamespace(size=0,successful=0)
        self.updates=self.carry=0
        self.rows=[]
    def add(self,rows):
        self.rows=rows
        self.replay.size=len(rows)
        self.replay.successful=sum(r['successful_followup'] for r in rows)
    def quota(self,episode,new):return 0

class ProfileBRewardTests(unittest.TestCase):
    def test_first_solution_absorbs_K_and_preserves_B(self):
        run=BASE/'runs/pb4_ddpg_v15'
        cfg=read(run/'selected_config.json')
        cfg['learning'].update(K_first_solution_only=True,K_n_step=1,B_n_step=1)
        result=read(run/'episodes/ep000001.json')['result']
        first=result['solutions'][0]
        self.assertLess(first['time'],cfg['scene']['maxTime'])
        agents={k:Collector() for k in ('B','K')}
        process_episode(agents,result,1,cfg)
        self.assertEqual(len(agents['K'].rows),sum(r['kind']=='K' and r['seq']<first['seq'] for r in result['trace']))
        self.assertEqual(len(agents['B'].rows),result['B_calls'])
        self.assertTrue(all(r['time']<=first['time'] for r in agents['K'].rows))
        self.assertTrue(agents['K'].rows[-1]['done'])
        # Once first success is fixed, all later cost improvements are irrelevant
        # to K's objective; they still contribute to B's complete objective.
        first_only=copy.deepcopy(result);first_only['solutions']=[first]
        other={k:Collector() for k in ('B','K')}
        process_episode(other,first_only,1,cfg)
        self.assertEqual(agents['K'].rows,other['K'].rows)
        self.assertNotEqual([r['reward'] for r in agents['B'].rows],[r['reward'] for r in other['B'].rows])

    def test_default_keeps_all_executed_K_actions(self):
        run=BASE/'runs/pb4_ddpg_v15';cfg=read(run/'selected_config.json')
        cfg['learning'].update(K_n_step=1,B_n_step=1)
        result=read(run/'episodes/ep000001.json')['result']
        agents={k:Collector() for k in ('B','K')}
        process_episode(agents,result,1,cfg)
        self.assertEqual(len(agents['K'].rows),result['K_calls'])
