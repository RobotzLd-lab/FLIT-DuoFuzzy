"""Freeze verified configurations and install the authorized PB2 demo."""
import os
from variant_verify import DEST, POLICY, CASES
from variant_search import *


def main():
    verified=read(DEST/'final_verification.json')
    assert verified['all_passed'] and len(verified['repetitions'])==5
    assert verified['model_sha256']==sha(POLICY)
    assert sha(DEST/'deployment_context.json')==sha(RUN/'maps/r093/context.json')
    labels=['flit','eit','fit','rrtconnect']; frozen={}
    for label,(planner,options) in zip(labels,CASES):
        paths=verified['repetitions'][0]['configurations']
        src=next(Path(p) for p in paths if Path(p).parent.name.startswith(planner+'_'))
        # A rejected RRT configuration can coexist; use exact selected options.
        candidates=[Path(p) for p in paths if read(Path(p))['experiment']['planner']==planner
                    and all(read(Path(p))['planner'][planner]['options'].get(k)==v for k,v in options.items())]
        assert len(candidates)==1
        cfg=read(candidates[0]); e=cfg['experiment']
        for k in list(e):
            if k.startswith('compatibility'):
                del e[k]
        e['executable']='visualization';e['replayFactor']=.01
        cfg['context']={NAME:{'contextFile':str(DEST/'deployment_context.json')}}
        write(DEST/'demo'/f'{label}.json',cfg); frozen[label]=cfg
    launcher='''#!/usr/bin/env bash
set -euo pipefail
demo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
case "${1:-flit}" in
  flit|eit|fit|rrtconnect) algorithm=${1:-flit} ;;
  *) echo "Usage: $0 {flit|eit|fit|rrtconnect}" >&2; exit 2 ;;
esac
cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy
exec ./bin/visualization -c "$demo_dir/$algorithm.json"
'''
    (DEST/'demo/run.sh').write_text(launcher);os.chmod(DEST/'demo/run.sh',0o755)
    install=DEST/'common_entry_install_20261118';install.mkdir(exist_ok=True)
    main_path=ROOT/'ompl/pdt/parameters/demo/visualization_demo.json'
    default=ROOT/'ompl/pdt/parameters/defaults/planners/default_FLITSTAR_RULES_V2.json'
    for p in [main_path,default]:
        backup=install/('before_'+p.name)
        assert not backup.exists(), 'Installation already performed; do not overwrite its backup'
        shutil.copy2(p,backup)
    main_cfg=read(main_path)
    main_cfg['experiment']=copy.deepcopy(frozen['flit']['experiment'])
    main_cfg['experiment']['loadDefaultPlannerConfig']=True
    main_cfg['context'][NAME]={'contextFile':str(DEST/'deployment_context.json')}
    for planner,options in CASES[1:]:
        main_cfg.setdefault('planner',{})[planner]={'options':options}
    write(main_path,main_cfg)
    write(default,{'planner':{FLIT:frozen['flit']['planner'][FLIT]}})
    records=[]
    for label,(planner,options) in zip(labels,CASES):
        cfg=copy.deepcopy(main_cfg);e=cfg['experiment'];e['planner']=planner
        e.update(executable='visualization_compatibility_check',compatibilityFrames=30000,
                 compatibilityTimeSeconds=.21,compatibilityOutput=str(install/f'{label}.trace.json'))
        write(install/f'{label}.json',cfg)
        done=subprocess.run([str(BUILD/'bin/visualization_compatibility_check'),'-c',str(install/f'{label}.json')],cwd=BUILD,capture_output=True,text=True,timeout=60)
        (install/f'{label}.log').write_text(done.stdout+done.stderr)
        assert done.returncode==0, done.stdout[-2000:]+done.stderr[-1000:]
        trace=read(install/f'{label}.trace.json');assert trace['valid']
        events=[f for f in trace['frames'] if 'solution_path' in f and f['time']<=.2]
        expected=verified['repetitions'][0]['rows'][labels.index(label)]['first_cost']
        assert events and abs(events[0]['cost']-expected)<1e-12
        records.append(dict(planner=planner,valid=True,first_time=events[0]['time'],
                            first_cost=events[0]['cost'],final_cost=events[-1]['cost']))
        print('INSTALLED_CHECK',label,records[-1],flush=True)
    write(install/'verification.json',records)
    locked=[POLICY,Path(str(POLICY)+'.json'),DEST/'deployment_context.json',main_path,default]
    locked+=list((DEST/'demo').glob('*'))
    write(DEST/'demo_selection_lock.json',dict(map='r093',seed=160070,window=.2,
        model_episode=128,planner_options={p:o for p,o in CASES},
        artifacts={str(p):sha(p) for p in locked},verified_runs=20,
        gui_binary_sha256=sha(BUILD/'bin/visualization'),
        checker_binary_sha256=sha(BUILD/'bin/visualization_compatibility_check')))
    write(install/'installation.json',dict(main=str(main_path),default_model=str(default),
        backup_directory=str(install),seed_shared_by_all_planners=160070,
        other_contexts_preserved=True,shared_baseline_defaults_changed=False))


if __name__=='__main__':
    main()
