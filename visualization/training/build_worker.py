"""Build an isolated PA2 worker using the archived DDPG core objects and ABI."""
from pathlib import Path
import re
import shlex
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
OLD = ROOT / 'ddpg_training/build'
flags = (OLD / 'CMakeFiles/paper_training_worker.dir/flags.make').read_text()
options = []
for key in ('CXX_FLAGS', 'CXX_DEFINES', 'CXX_INCLUDES'):
    options += shlex.split(re.search(r'^'+key+r' = (.*)$', flags, re.M)[1])
obj = BASE / 'build/worker.o'
subprocess.run(['/usr/bin/c++', *options, '-c', str(BASE/'cpp/worker.cpp'), '-o', str(obj)], check=True)
link = shlex.split((OLD/'CMakeFiles/paper_training_worker.dir/link.txt').read_text())
for index, value in enumerate(link):
    if value.endswith('.o'):
        link[index] = str(obj) if 'paper_training_worker.dir' in value else str(OLD/value)
temporary_binary = BASE/'build/pa2_worker.next'
link[link.index('-o')+1] = str(temporary_binary)
subprocess.run(link, cwd=OLD, check=True)

temporary_binary.replace(BASE/'build/pa2_worker')
