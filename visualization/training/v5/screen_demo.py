"""Select candidate recordings without relaxing the joint trajectory gate."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent))
from map_search import BASE,read,write
from evaluate import probe,FLIT


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    p.add_argument('--episodes',type=int,nargs='+',default=[128,192]);p.add_argument('--max-seeds',type=int,default=64)
    a=p.parse_args();run=BASE/'runs'/a.run;cfg=read(run/'prepared_config.json')
    rows=[];candidates=[]
    for seed in cfg['experiment']['demo_seed_candidates'][:a.max_seeds]:
        for ep in a.episodes:
            model=run/'exports'/('ep%06d.model'%ep)
            out=run/'trained_gui_screen'/('ep%06d_s%s'%(ep,seed))
            r=probe(run,FLIT,seed,out,model)
            rows.append(r)
            if r['joint_flit_gate']:
                candidates.append(dict(model=str(model),folder=str(out),**r))
            write(run/'trained_gui_screen/progress.json',dict(completed=len(rows),candidates=candidates,
                best_B_span=max(x['B_span'] for x in rows),best_clear_B_jumps=max(x['clear_B_jumps'] for x in rows)))
        if len(candidates)>=2:
            break
    write(run/'trained_gui_screen/summary.json',dict(rows=rows,candidates=candidates))
    print('SCREEN_COMPLETE',len(rows),'candidates',len(candidates),flush=True)


if __name__=='__main__':
    main()
