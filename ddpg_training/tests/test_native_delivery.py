import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from ddpg_training.src import delivery,native_evaluation
from ddpg_training.src.common import config,read,write


class NativeDeliveryTests(unittest.TestCase):
    def fixture(self,root,version='pa8_fuzzy_ddpg_v3_9'):
        run=root/'run';run.mkdir()
        table=root/'model.bin';table.write_bytes(b'SYNTHETIC TEST ONLY')
        write(str(table)+'.json',{'inference_contract':'fuzzy_ddpg_v2'})
        write(run/'config.json',{'version':version})
        selected={'table':str(table)}
        write(run/'selected.json',selected);write(run/'complete.json',{'selected':selected})
        return run,selected

    def test_historical_private_export_is_not_blindly_redeployed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,_=self.fixture(Path(tmp),'pa8_fuzzy_ddpg_v3_5')
            with self.assertRaisesRegex(RuntimeError,'Historical private-runtime'):
                delivery.locked(run)

    def test_deployment_preserves_learned_interface_and_old_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,selected=self.fixture(root)
            path=root/'ompl/pdt/parameters/defaults/planners/default_FLITSTAR.json'
            write(path,{'planner':{'default_FLITSTAR':{'type':'LearnedFLITstar','tensorFile':'old'}}})
            write(run/'benchmark_snapshot.json',{'planners':{'default_FLITSTAR':{
                'type':'FLITstar','options':{'initialBatchSize':100,'numInitialCollisionChecks':15}}}})
            with patch.object(delivery,'ROOT',root),patch.object(delivery.tables,'validate_identity'):
                delivery.deploy(run)
            value=read(path)['planner']['default_FLITSTAR']
            self.assertEqual(value['type'],'LearnedFLITstar')
            self.assertEqual(value['modelInterface'],'fuzzy_ddpg_v2')
            self.assertEqual(value['tensorFile'],selected['table'])
            self.assertEqual(len(list((run/'deployment').glob('*before.json'))),1)

    def test_report_uses_one_native_global_root_and_100_normal_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);cfg=config();selected={'table':'fixture.bin'}
            write(run/'seeds.json',{'display':[list(range(117,217))]})
            write(run/'benchmark_snapshot.json',{'synthetic':True})
            calls=[]
            def fake_evaluate(cfg,frozen,table,directory,seed,runs,**kwargs):
                calls.append((seed,runs,kwargs));Path(directory).mkdir(parents=True)
                return {'comparison':{'FIT':{'status':'synthetic'},'EIT':{'status':'synthetic'}}}
            with patch.object(delivery,'locked',return_value=(run,selected,cfg)), \
                 patch.object(native_evaluation,'evaluate',side_effect=fake_evaluate):
                delivery.report(run)
            self.assertEqual(calls,[(117,100,{'report':True})])


if __name__=='__main__':unittest.main()
