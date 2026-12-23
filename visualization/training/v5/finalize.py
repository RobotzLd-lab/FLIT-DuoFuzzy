"""Repeat all joint gates before writing independent recording configurations."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent))
from map_search import BASE,ROOT,read,write,sha
from evaluate import probe,configuration,FLIT


def finalize(run):
    candidates=read(run/'trained_gui_screen/summary.json')['candidates']
    candidates=sorted(candidates,key=lambda r:r['first_time'])
    selected=None
    for candidate in candidates:
        model=Path(candidate['model']);seed=candidate['seed']
        folder=run/'final_verification'/('flit_ep%s_s%s'%(candidate['model_episode'],seed))
        rows=[probe(run,FLIT,seed,folder/str(i),model) for i in range(5)]
        if all(r['joint_flit_gate'] for r in rows):
            selected=dict(model=str(model),seed=seed,repeats=rows)
            break
    if not selected:
        write(run/'final_verification/summary.json',dict(all_data_gates_passed=False,reason='No FLIT candidate passes all five repeated joint gates'))
        return False
    latest_flit=max(r['first_time'] for r in selected['repeats'])
    flit_cost=max(r['first_cost'] for r in selected['repeats'])
    chosen={FLIT:selected};screened=[]
    seeds=[selected['seed']]+[s for s in read(run/'prepared_config.json')['experiment']['demo_seed_candidates'] if s!=selected['seed']]
    def gate(r,planner):
        return bool(r['valid'] and r['covers_window'] and r['first_time'] is not None and
            r['first_time']-latest_flit>=.01 and 1-latest_flit/r['first_time']>=.15 and
            r['first_cost']>=flit_cost*1.05 and
            ((r['relative_drop']==0. and len(r['events'])==1) if planner=='defaultRRTConnect' else r['relative_drop']>=.02))
    for planner in ['defaultEITstar','defaultFITstar','defaultRRTConnect']:
        for seed in seeds:
            r=probe(run,planner,seed,run/'baseline_gui_screen'/(planner+'_s'+str(seed)))
            screened.append(r);write(run/'baseline_gui_screen/summary.json',screened)
            if not gate(r,planner):
                continue
            rows=[probe(run,planner,seed,run/'final_verification'/(planner+'_s'+str(seed))/str(i)) for i in range(5)]
            if all(gate(r,planner) for r in rows):
                chosen[planner]=dict(seed=seed,repeats=rows)
                break
        if planner not in chosen:
            write(run/'final_verification/summary.json',dict(all_data_gates_passed=False,
                reason='No default-parameter baseline case passes five repeats: '+planner,chosen=chosen))
            return False
    report=dict(all_data_gates_passed=True,actual_desktop_window_inspected=False,
        same_fixed_map_sha256=sha(run/'deployment_context.json'),selected=chosen,
        scope='Selected recording cases on one fixed map; not an unbiased cross-map advantage claim')
    write(run/'final_verification/summary.json',report)
    names={FLIT:'flit','defaultEITstar':'eit','defaultFITstar':'fit','defaultRRTConnect':'rrtconnect'}
    files={}
    ref=read(run/'prepared_config.json')['reward']['reference_cost']
    plot_min=math.floor(ref*10)/10
    plot_max=max(plot_min+.5,math.ceil(max(r['first_cost'] for case in chosen.values() for r in case['repeats'])*10)/10+.05)
    for planner,case in chosen.items():
        cfg=configuration(run,planner,case['seed'],Path(selected['model']) if planner==FLIT else None)
        cfg['experiment']['executable']='visualization'
        cfg['experiment']['costPlotRange']=[plot_min,plot_max]
        for key in list(cfg['experiment']):
            if key.startswith('compatibility'):
                del cfg['experiment'][key]
        path=run/'demo'/(names[planner]+'.json');write(path,cfg)
        files[str(path)]=sha(path)
    script='''#!/usr/bin/env bash
set -euo pipefail
demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in flit|eit|fit|rrtconnect) ;; *) printf 'Usage: %s {flit|eit|fit|rrtconnect}\\n' "$0" >&2; exit 2;; esac
cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy
exec ./bin/visualization -c "$demo_dir/$1.json"
'''
    path=run/'demo/run.sh';path.write_text(script);path.chmod(0o755)
    write(run/'demo_selection_lock.json',dict(map_sha256=report['same_fixed_map_sha256'],
        model_sha256=sha(Path(selected['model'])),cases=chosen,configuration_sha256=files,
        numerical_gate_repeats=5,actual_window_inspected=False))
    write(run/'WORK_STATUS.json',dict(phase='data_verified_recording_configs_ready',training_started=True,
        all_data_gates_passed=True,final_visual_goal_completed=False,
        remaining='Actual desktop window inspection and user recording',old_demo_preserved=True))
    print('RECORDING_CONFIGS_READY',run,flush=True)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    finalize(BASE/'runs'/a.run)
