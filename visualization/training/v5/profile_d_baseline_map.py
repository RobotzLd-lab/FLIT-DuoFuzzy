"""Select PROFILE_D training geometry using baseline delay and a native-checkable short route."""
import argparse
import profile_d_rank as g

def screen(ids,seeds,window,eit_batch=None):
 for ident in ids:
  c=g.read(g.RUN/'maps'/ident/'map.json');ref=c['reference']['cost']
  for seed in seeds:
   f=g.probe(c,g.ds.PLANNERS[2],seed,window,panel='costaware_geometry_screen')
   print('FIT',ident,seed,f.get('first_time'),f.get('first_cost'),flush=True)
   if not f.get('valid') or f.get('first_time') is None or not .025<f['first_time']<window*.85 or ref>f['first_cost']*.98:continue
   e=g.ds.probe(c,g.ds.PLANNERS[1],seed,window=window,panel='costaware_geometry_screen',options={'batchSize':eit_batch} if eit_batch else None)
   print('EIT',ident,seed,e.get('first_time'),e.get('first_cost'),flush=True)
   if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.025 or e['first_time']<f['first_time']*1.25 or ref>e['first_cost']*.98:continue
   r=g.probe(c,g.ds.PLANNERS[3],seed,window,panel='costaware_geometry_screen')
   print('RRTC',ident,seed,r.get('first_time'),r.get('first_cost'),flush=True)
   if not r.get('valid') or (r.get('first_time') is not None and (r['first_time']<=e['first_time'] or ref>r['first_cost']*.98)):continue
   g.write(g.RUN/'geometry_candidate.json',dict(map=c,seed=seed,window=window,baseline_rows=[e,f,r],eit_batch_override=eit_batch,phase='Map potential only; shorter reference is not a FLIT result; fresh training and joint testing required'));return

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--maps',nargs='+',default=['g13','g07','g14']);p.add_argument('--seeds',type=int,nargs='+',default=list(range(241000,241016)));p.add_argument('--window',type=float,default=.3);p.add_argument('--eit-batch',type=int);a=p.parse_args();g.setup();screen(a.maps,a.seeds,a.window,a.eit_batch)
