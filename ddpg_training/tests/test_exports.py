"""Check the public policy exports using the Python standard library."""
import json
from pathlib import Path
import struct
import unittest


ROOT = Path(__file__).resolve().parents[2]
FIELDS = {'objective', 'goalType', 'dimensions', 'boundarySideLengths',
          'collisionCheckResolution'}


class ExportTests(unittest.TestCase):
    def test_model_pairs(self):
        models = ROOT / 'models'
        rules = sorted(models.glob('rules/*.model'))
        tables = sorted(models.glob('tables/*.bin'))
        self.assertEqual((len(rules), len(tables)), (4, 12))
        for path in rules + tables:
            with self.subTest(export=path.name):
                metadata = json.loads(Path(str(path) + '.json').read_text())
                self.assertTrue(metadata['kind'].startswith('flit_'))
                self.assertEqual(metadata['observation_version'], 'flit_observation_v1')
                for key in ('scene', 'source_training_scene'):
                    if key in metadata:
                        self.assertLessEqual(set(metadata[key]), FIELDS)
                self.assertIn('dimensions', metadata['scene'])
                for key in ('rgg_eta', 'radiusFactor'):
                    self.assertEqual(metadata['planner'][key], 1.001)
                if path.suffix == '.bin':
                    with path.open('rb') as handle:
                        magic, bins = struct.unpack('<8sI', handle.read(12))
                    self.assertEqual((magic, bins), (b'FLITDP01', 201))
                    self.assertEqual(path.stat().st_size, 12 + 8 * bins**3)
                    self.assertEqual(ROOT / metadata['table'], path)
                else:
                    policy = json.loads(path.read_text())
                    self.assertEqual(policy['format'], 'flit_explicit_tsk_v2')
                    self.assertEqual(set(policy['controllers']), {'B', 'K'})
                    self.assertEqual(len(policy['rule_order']), 27)
