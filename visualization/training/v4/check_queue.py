"""ASan regression and fix evidence for the actual deployment queue implementation."""
import json, os, shlex, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BUILD=ROOT/'ompl/pdt/build-fuzzy'
OUT=ROOT/'visualization/training/runs/pb2_rules_v4_first/diagnostics'
TMP=OUT/'queue_asan_build';TMP.mkdir(exist_ok=True)
flags={k:shlex.split(v) for line in (BUILD/'src/factories/CMakeFiles/pdt_learned_flit_core.dir/flags.make').read_text().splitlines()
 if ' = ' in line for k,v in [line.split(' = ',1)]}
args=['/usr/bin/c++','-O1','-g','-fsanitize=address','-fno-omit-frame-pointer','-std=c++17']+flags['CXX_DEFINES']+flags['CXX_INCLUDES']
source=ROOT/'ompl/pdt/src/factories/learned_flit/core_v1/overlay/ompl/geometric/planners/informedtrees/flitstar/src/ForwardQueue.cpp'
test=ROOT/'ompl/pdt/test/learned_flit_queue.cpp'
subprocess.run(args+['-c',str(test),'-o',str(TMP/'test.o')],check=True)
original=source.read_text(); anchor='const auto edge = get(it).second;\n                queue_.erase(it);'
assert original.count(anchor)==1
report={}
for kind in ['regression','fixed']:
 src=TMP/(kind+'.cpp');src.write_text(original.replace(anchor,anchor.replace('const auto edge','const auto &edge')) if kind=='regression' else original)
 obj=TMP/(kind+'.o');subprocess.run(args+['-c',str(src),'-o',str(obj)],check=True)
 link=shlex.split((BUILD/'src/experiments/CMakeFiles/visualization_compatibility_check.dir/link.txt').read_text())
 index=next(i for i,s in enumerate(link) if s.endswith('visualization_compatibility.cpp.o'));link[index]=str(TMP/'test.o')
 link[1:1]=['-fsanitize=address',str(obj)]
 binary=TMP/kind;link[link.index('-o')+1]=str(binary)
 subprocess.run(link,cwd=BUILD/'src/experiments',check=True)
 env=dict(os.environ,ASAN_OPTIONS='detect_leaks=0:halt_on_error=1')
 p=subprocess.run([str(binary)],env=env,capture_output=True,text=True)
 log=p.stdout+p.stderr;(OUT/f'queue_asan_{kind}.log').write_text(log)
 report[kind]={'exit_code':p.returncode,'heap_use_after_free':'heap-use-after-free' in log}
 if kind=='regression':assert p.returncode and report[kind]['heap_use_after_free'],log
 else:assert p.returncode==0,log
(OUT/'queue_asan_result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
