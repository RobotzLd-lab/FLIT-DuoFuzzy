"""Prepare the alternate configuration."""
import argparse,copy,itertools,math,shutil,json,subprocess
from pathlib import Path
import profile_c_rank as d
from map_search import BASE,ROOT,read,write,sha,rectangle,rectangle_union_area
RUN=BASE/'runs/pc2_alt_v4_screen'
PREV=BASE/'runs/pc2_rank_v3_screen'
NAME='alternateProfileC2D'
MODEL=d.MODEL

def setup():
    d.RUN=d.ds.RUN=RUN;d.NAME=d.ds.NAME=NAME;d.ds.MODEL=MODEL
    from pathlib import Path
    import os
    import json
    target = RUN / 'maps.json'
    if target.exists():
        return
    cases = json.loads(Path(os.environ['FLIT_CASES_FILE']).read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Provide a non-empty list of experiment inputs')
    for item in cases:
        key = item['id']
        if not key.isalnum():
            raise ValueError('Expected an alphanumeric case ID')
        write(RUN/'maps'/key/'map.json', item)
    write(target, cases)

def screen(ids,seeds,window):
    cases=read(RUN/'maps.json')
    for ident in ids:
      c=next(x for x in cases if x['id']==ident)
      for seed in seeds:
        f=d.probe(c,d.ds.PLANNERS[2],seed,window=window)
        print('FIT',ident,seed,f.get('first_time'),f.get('valid'),f.get('error','')[-150:],flush=True)
        if not f.get('valid') or f.get('first_time') is None:continue
        l=d.probe(c,d.ds.FLIT,seed,window=window)
        print('FLIT',ident,seed,l.get('first_time'),l.get('B_values'),l.get('error','')[-150:],flush=True)
        if not d.dynamic(l) or l.get('first_time') is None or f['first_time']-l['first_time']<.025:continue
        e=d.probe(c,d.ds.PLANNERS[1],seed,window=window)
        print('EIT',ident,seed,e.get('first_time'),e.get('valid'),flush=True)
        if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.025 or e['first_time']<f['first_time']*1.25:continue
        r=d.probe(c,d.ds.PLANNERS[3],seed,window=window);rows=[l,e,f,r]
        ok=d.gate(rows,window)
        print('JOINT',ident,seed,[x.get('first_time') for x in rows],ok,flush=True)
        if ok:
            write(RUN/'candidate.json',dict(map=c,seed=seed,window=window,rows=rows,passed=True,model=str(MODEL)));return

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['screen','verify','setup']);p.add_argument('--maps',nargs='+',default=['s00','s01','s02','s03']);p.add_argument('--seeds',type=int,nargs='+',default=[231004]+list(range(232000,232012)));p.add_argument('--window',type=float,default=.4)
    a=p.parse_args();setup()
    if a.action=='screen':screen(a.maps,a.seeds,a.window)
    elif a.action=='verify':d.verify()
