import unittest
from ddpg_training.src.common import BUILD, run_json


class QueueCacheTests(unittest.TestCase):
    def test_updates_remove_pop_rebuild_and_clear_preserve_cache_membership(self):
        result=run_json([BUILD/'paper_queue_check'])
        self.assertEqual(result['incoming_entries'],1)
        self.assertEqual(result['repeated_updates'],1000)
        self.assertTrue(result['remove_pop_rebuild_clear_passed'])
        self.assertTrue(result['lazy_effort_cache_passed'])


if __name__=='__main__': unittest.main()
