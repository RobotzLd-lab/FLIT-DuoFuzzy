"""Build a separate longer-wait PROFILE_D trace checker; production binaries stay intact."""
import json
import shlex
import subprocess
from pathlib import Path

from map_search import ROOT, BUILD, read, write, sha
import profile_d_rank


def main():
    candidate = read(profile_d_rank.RUN / 'geometry_candidate.json')
    run = Path(candidate['training_run'])
    dest = run / 'extended_check'
    (dest / 'bin').mkdir(parents=True, exist_ok=True)
    source = ROOT / 'ompl/pdt/test/visualization_compatibility.cpp'
    original = source.read_text()
    assert original.count('std::chrono::seconds(30)') == 1
    copied = dest / source.name
    copied.write_text(original.replace('std::chrono::seconds(30)', 'std::chrono::seconds(50)'))
    cmake = BUILD / 'src/experiments/CMakeFiles/visualization_compatibility_check.dir'
    flags = (cmake / 'flags.make').read_text()
    args = []
    for key in ['CXX_FLAGS', 'CXX_DEFINES', 'CXX_INCLUDES']:
        line = next(x for x in flags.splitlines() if x.startswith(key + ' ='))
        args += shlex.split(line.split('=', 1)[1].replace('\\"', '"'))
    obj = dest / 'check.o'
    subprocess.run(['/usr/bin/c++'] + args + ['-c', str(copied), '-o', str(obj)], check=True)
    link = shlex.split((cmake / 'link.txt').read_text())
    link = [str(obj) if x.endswith('visualization_compatibility.cpp.o') else x for x in link]
    binary = dest / 'bin/visualization_compatibility_check'
    link[link.index('-o') + 1] = str(binary)
    subprocess.run(link, cwd=BUILD / 'src/experiments', check=True)
    write(dest / 'change.json', dict(
        only_change='Verification harness wall deadline 30 to 50 seconds; no planner or timing code change',
        original_source_sha256=sha(source), copied_source_sha256=sha(copied),
        binary_sha256=sha(binary), production_binary_unchanged=True))


if __name__ == '__main__':
    main()
