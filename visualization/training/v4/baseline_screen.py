"""Actual GUI baseline screening, explicitly covering the full planning window."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)];os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,NAME,read,write
seed=130064
rows=[]
for planner in ['defaultEITstar','defaultFITstar','defaultRRTConnect']:
 out=RUN/'baseline_time_screen'/f'default_{planner}_s{seed}'
 r=read(out/'summary.json') if (out/'summary.json').exists() else gui(None,seed,out,planner=planner,frames=30000,time_target=.16)
 rows.append(r);print('BASELINE_FULL_TIME',planner,r['first_time'],r['first_cost'],r['events'],flush=True)
write(RUN/'baseline_time_screen/defaults.json',rows)
