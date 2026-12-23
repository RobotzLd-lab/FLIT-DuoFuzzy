"""External maps must resolve identically in PDT and frozen training requests."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ddpg_training.src.common import ROOT, read
from ddpg_training.src.native_evaluation import resolve_context_files, resolve_defaults


class ContextFileTests(unittest.TestCase):
    def setUp(self):
        self.run = ROOT/'ddpg_training/runs/pb4_ddpg_v18'
        self.name = 'profileB4D'
        self.scene = read(self.run/'deployment_context.json')['context'][self.name]
        self.checker = ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_budget_check'

    def test_daily_defaults_expand_exact_geometry_and_local_budget(self):
        daily = read(ROOT/'ompl/pdt/parameters/demo/benchmark_demo.json')
        actual = resolve_defaults(daily, ROOT/'ompl/pdt/parameters/demo')['context'][self.name]
        overrides = read(ROOT/'ompl/pdt/parameters/defaults/contexts/default_profile_b.json')['context'][self.name]
        expected = dict(self.scene, maxTime=overrides['maxTime'])
        self.assertEqual(actual, expected)
        self.assertNotIn('contextFile', actual)

    def test_relative_reference_native_loading_and_geometry_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); (folder/'maps').mkdir()
            (folder/'maps/scene.json').write_text(json.dumps({'context': {self.name: self.scene}}))
            scene = {'contextFile': 'maps/scene.json', 'maxTime': .6}
            patch = {'context': {self.name: scene}}
            self.assertEqual(resolve_context_files(patch, folder)['context'][self.name], dict(self.scene, maxTime=.6))
            frozen = read(self.run/'benchmark_snapshot.json')
            request = copy.deepcopy(frozen['source'])
            request['planner'] = frozen['planners']
            request['planner']['default_FLITSTAR']['tensorFile'] = str(ROOT/'models/tables/flit_c97e3923.bin')
            request['experiment'].update(executable='any', planners=['default_FLITSTAR'])
            for kind in ('Context','Planner','Objective','Report'):
                request['experiment']['loadDefault'+kind+'Config'] = False
            request['context'] = patch['context']
            path = folder/'request.json'
            path.write_text(json.dumps(request))
            proc = subprocess.run([str(self.checker), '-c', str(path)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
            self.assertIn('BUDGET_VALIDATED 0.6', proc.stdout)
            request['context'][self.name]['start'] = list(self.scene['start'])
            request['context'][self.name]['start'][0] -= 1e-8
            path.write_text(json.dumps(request))
            proc = subprocess.run([str(self.checker), '-c', str(path)], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('mismatch: start', proc.stdout+proc.stderr)

    def test_bad_references_are_rejected_by_native_and_python(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for label, data in [('missing_name', {'context': {'other': self.scene}}),
                                ('nested', {'context': {self.name: {'contextFile': 'again.json'}}})]:
                external = folder/(label+'.json'); external.write_text(json.dumps(data))
                source = {'context': {self.name: {'contextFile': str(external)}}}
                with self.assertRaises(ValueError): resolve_context_files(source, folder)
                source['experiment'] = {'loadDefault'+k+'Config':False for k in ('Context','Planner','Objective','Report')}
                path = folder/'request.json'; path.write_text(json.dumps(source))
                proc = subprocess.run([str(self.checker), '-c', str(path)], cwd=ROOT, capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn('contextFile', proc.stdout+proc.stderr)


if __name__ == '__main__':
    unittest.main()
