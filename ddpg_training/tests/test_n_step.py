import unittest
from ddpg_training.src.objective import n_step


class NStepTests(unittest.TestCase):
    def rows(self):
        return [dict(action=3.,reward=float(i+1),discount=.5,dt=.1,done=i==3,
            observation=[0,0,1],next_observation=[i/10,0,1],successful_followup=i==2)
            for i in range(4)]

    def test_discount_products_and_real_endpoint(self):
        rows=self.rows();out=n_step(rows,3)
        self.assertEqual(out[0]['reward'],1+.5*2+.25*3)
        self.assertEqual(out[0]['discount'],.125)
        self.assertFalse(out[0]['done'])
        self.assertEqual(out[0]['next_observation'],rows[2]['next_observation'])
        self.assertTrue(out[0]['successful_followup'])
        self.assertEqual(out[0]['action'],rows[0]['action'])
        self.assertEqual(len(out),len(rows))
        self.assertEqual(rows[0]['reward'],1)

    def test_terminal_closes_bootstrap_and_shortens_last_window(self):
        out=n_step(self.rows(),32)
        self.assertEqual(out[0]['reward'],1+.5*2+.25*3+.125*4)
        self.assertTrue(out[0]['done'])
        self.assertEqual(out[0]['n_step_count'],4)
        self.assertEqual(out[-1]['n_step_count'],1)
        self.assertEqual(out[-1]['reward'],4)
        self.assertTrue(out[-1]['done'])

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):n_step(self.rows(),0)


if __name__=='__main__':unittest.main()
