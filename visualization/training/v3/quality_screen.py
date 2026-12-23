"""Ablate the existing cost/effort priority setting before a second pilot."""
import json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir());sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import *
rows=[]
for modelname,model in [('v2',BASE/'runs/pb2_rules_v2/exports/ep000320.model'),('lowK',constant_model(100,1.05))]:
 for initial in [50,100,200,300]:
  for checks in [1,15]:
   options={'initialBatchSize':initial,'numInitialCollisionChecks':checks,'initialSuboptimalityFactor':1.}
   rows.append(evaluate(f'{modelname}_costfirst_initial{initial}_checks{checks}',model=model,options=options,seeds=range(120010,120014),panel='quality_search_screen'))
write(RUN/'quality_search_screen/selected.json',max(rows,key=lambda r:(r['successes'],r['mean_early_utility'])))
