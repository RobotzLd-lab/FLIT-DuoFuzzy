"""Verify that reported costs belong to the FIRST valid displayed paths."""
import math
import profile_d_trained as t
from map_search import read,write

def main():
 t.setup();proof=read(t.RUN/'verification.json');assert proof['all_passed'];rows=[]
 for rep in proof['repetitions']:
  for summary in rep['rows']:
   directory=next((t.RUN/proof['validation_panel']/t.CASE['id']).glob(summary['planner']+'_s%d_repeat%d_w%03dms'%(summary['seed'],rep['repeat'],round(proof['candidate']['window']*1000))))
   trace=read(directory/'trace.json')['frames'];first=next(f for f in trace if f['cost'] is not None)
   assert first['time']==summary['first_time'] and first['cost']==summary['first_cost']
   path=first['solution_path'];cost=sum(math.dist(a,b) for a,b in zip(path,path[1:]))
   assert abs(cost-first['cost'])<1e-9
   assert all(f['cost'] is None for f in trace if f['iteration']<first['iteration'])
   rows.append(dict(repeat=rep['repeat'],planner=summary['planner'],first_iteration=first['iteration'],time=first['time'],reported_first_cost=first['cost'],independent_path_length=cost,earlier_frames_all_unsolved=True))
 write(t.RUN/'first_solution_audit.json',dict(all_passed=True,definition='Earliest finite cost in the raw GUI data-thread trace, and independent Euclidean path length',runs=rows))
 print('FIRST COST AUDIT:',len(rows),'traces verified')

if __name__=='__main__':main()
