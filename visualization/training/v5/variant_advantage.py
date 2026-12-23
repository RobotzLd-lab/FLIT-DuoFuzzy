"""Latest user goal: FLIT finds the short route; baselines may stay on detours."""
from variant_search import *


if __name__=='__main__':
    cases=[c for c in read(RUN/'maps.json') if c['id']<'r096']
    # Prefer irregular obstacles distributed over the whole field.
    cases.sort(key=lambda c:(c['id']<'r064',c['reference']['cost']))
    all_rows=[];flit_candidates=[];joint=[]
    for flit_seed in [160070,160071,160072]:
        for c in cases:
            flit=probe(c,FLIT,flit_seed,panel='advantage_gui',window=.2);all_rows.append(flit)
            print('FLIT',c['id'],flit_seed,flit.get('route_mode'),flit.get('near_time'),flit.get('near_cost'),flit.get('B_span'),flit.get('flit_visual_gate'),flush=True)
            if not flit.get('flit_visual_gate'):
                continue
            flit_candidates.append(flit)
            choices={}
            for planner in ['defaultEITstar','defaultFITstar','defaultRRTConnect']:
                for seed in [flit_seed,160040,160050,160000,160075,160076]:
                    r=probe(c,planner,seed,panel='advantage_gui',window=.2);all_rows.append(r)
                    separation_to_flit=separation(r['events'][-1]['path'],flit['near_path']) if r.get('events') else 0.
                    gap_ratio=r['events'][-1]['cost']/flit['near_cost'] if r.get('events') else 0.
                    r['separation_to_flit']=separation_to_flit;r['cost_ratio_to_flit']=gap_ratio
                    ok=r.get('valid') and r.get('first_time') and r['first_time']<=.16 and gap_ratio>=1.20 and separation_to_flit>=.10
                    print('BASE',c['id'],planner,seed,r.get('first_time'),gap_ratio,separation_to_flit,bool(ok),flush=True)
                    if ok:
                        choices[planner]=r;break
                if planner not in choices:break
            record=dict(map=c['id'],flit=flit,baselines=choices)
            joint.append(record)
            write(RUN/'advantage_progress.json',dict(completed=len(all_rows),flit_candidates=flit_candidates,candidates=joint,
                successful=[r for r in joint if len(r['baselines'])==3]))
            if len(choices)==3:
                print('JOINT_ADVANTAGE_CANDIDATE_READY',c['id'],flush=True);raise SystemExit(0)
    print('NO_FULL_CANDIDATE_YET',flush=True)
