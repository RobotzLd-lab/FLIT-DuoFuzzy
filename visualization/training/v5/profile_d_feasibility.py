"""Geometry-only screening; dynamics must be retrained and verified before delivery."""
import argparse
import profile_d_rank as g

def screen(ids,seeds,window):
 for ident in ids:
  c=g.read(g.RUN/'maps'/ident/'map.json')
  for seed in seeds:
   l=g.ds.probe(c,g.ds.FLIT,seed,panel='costaware_geometry_screen',window=window,options={'initialSuboptimalityFactor':1.0})
   print('FLIT',ident,seed,l.get('first_time'),l.get('first_cost'),flush=True)
   if not l.get('valid') or l.get('first_time') is None or l['first_time']>.14:continue
   f=g.probe(c,g.ds.PLANNERS[2],seed,window,panel='costaware_geometry_screen')
   print('FIT',ident,seed,f.get('first_time'),f.get('first_cost'),f.get('valid'),flush=True)
   if not f.get('valid') or f.get('first_time') is None or f['first_time']-l['first_time']<.015 or l['first_cost']>f['first_cost']*.97:continue
   e=g.probe(c,g.ds.PLANNERS[1],seed,window,panel='costaware_geometry_screen')
   print('EIT',ident,seed,e.get('first_time'),e.get('first_cost'),e.get('valid'),flush=True)
   if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.02 or e['first_time']<f['first_time']*1.2 or l['first_cost']>e['first_cost']*.97:continue
   r=g.probe(c,g.ds.PLANNERS[3],seed,window,panel='costaware_geometry_screen')
   print('RRTC',ident,seed,r.get('first_time'),r.get('first_cost'),r.get('valid'),flush=True)
   if not r.get('valid') or (r.get('first_time') is not None and (r['first_time']<=e['first_time'] or r['first_cost']<=l['first_cost'])):continue
   g.write(g.RUN/'geometry_candidate.json',dict(map=c,seed=seed,window=window,rows=[l,e,f,r],model=str(g.MODEL),phase='geometry feasibility only; B/K dynamics not yet accepted',flit_option_override={'initialSuboptimalityFactor':1.0}));return

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--maps',nargs='+',default=['g07','g13','g01']);p.add_argument('--seeds',type=int,nargs='+',default=list(range(241000,241008)));p.add_argument('--window',type=float,default=.3)
 a=p.parse_args();g.setup();screen(a.maps,a.seeds,a.window)
