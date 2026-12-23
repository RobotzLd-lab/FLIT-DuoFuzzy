"""Create a private planner overlay. Never edit or install the production planner."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
REL = Path('ompl/geometric/planners/informedtrees')


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Upstream source changed; inspect overlay anchor: ' + old[:100])
    return text.replace(old, new, 1)


def prepare(destination):
    destination.mkdir(parents=True, exist_ok=True)
    source = ROOT if (ROOT / 'FLITstar.h').is_file() else ROOT / 'ompl/src' / REL
    target = destination / REL
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'flitstar', target / 'flitstar', dirs_exist_ok=True)
    (target / 'src').mkdir(exist_ok=True)
    cpp = source / ('FLITstar.cpp' if source == ROOT else 'src/FLITstar.cpp')
    for name in ['FLITstar.h', 'src/FLITstar.cpp']:
        shutil.copy2(cpp if name.endswith('.cpp') else source / name, target / name)
    manifest = {}
    for path in [source / 'FLITstar.h', cpp, *sorted((source / 'flitstar').rglob('*'))]:
        if path.is_file():
            manifest[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (destination / 'upstream_hashes.json').write_text(json.dumps(manifest, indent=2) + '\n')

    path = target / 'FLITstar.h'
    text = path.read_text()
    text = replace_once(text, '#include <memory>', '#include <memory>\n#include <functional>')
    text = replace_once(text, 'explicit FLITstar(', '''using PaperAction = std::function<double(const std::string &, const std::vector<double> &)>;
            PaperAction paperAction_;
            std::function<void()> paperSolutionCallback_;
            void setPaperAction(PaperAction action) { paperAction_ = action; graph_.paperAction_ = action; }
            explicit FLITstar(''')
    path.write_text(text)

    path = target / 'src/FLITstar.cpp'
    text = path.read_text()
    text = replace_once(text, 'if (useOptimizedDeployment_ && !trainningModeOn_)', '''if (paperAction_)
                {
                    if (firstTime_ || updated_)
                    {
                        updated_ = false;
                        if (firstTime_)
                        {
                            if (!graph_.addStates(initialBatchSize_, terminationCondition)) return;
                            firstTime_ = false;
                            numSparseCollisionChecksCurrentLevel_ = initialNumSparseCollisionChecks_;
                            numSparseCollisionChecksPreviousLevel_ = 0u;
                            restartReverseSearch();
                            forwardQueue_->clear();
                            expandStartVerticesIntoForwardQueue();
                        }
                        if (terminationCondition) return;
                        const auto action = paperAction_("B", graph_.paperObservation(nullptr));
                        if (!std::isfinite(action) || action < 20.0 || action > 200.0)
                            throw std::runtime_error("Paper B outside [20,200]");
                        setBatchSize(static_cast<unsigned int>(std::round(action)));
                        startTime_ = std::chrono::high_resolution_clock::now();
                    }
                }
                else if (useOptimizedDeployment_ && !trainningModeOn_)''')
    text = replace_once(text, '                updated_ = true;\n                if (!useOptimizedDeployment_',
                        '                updated_ = true;\n                if (paperSolutionCallback_) paperSolutionCallback_();\n                if (!useOptimizedDeployment_')
    # Sparse and full grids are not nested. A check count from a previous grid
    # cannot prove that the corresponding prefix on the full grid is valid.
    text = replace_once(text,
                        'if (useOptimizedDeployment_ && !trainningModeOn_ &&\n                (segmentCount == fullSegmentCount || numChecks <= 63u))',
                        'if ((paperAction_ && segmentCount == fullSegmentCount) ||\n                (useOptimizedDeployment_ && !trainningModeOn_ &&\n                 (segmentCount == fullSegmentCount || numChecks <= 63u)))')
    path.write_text(text)

    path = target / 'flitstar/RandomGeometricGraph.h'
    text = path.read_text()
    text = replace_once(text, '#include <limits>', '#include <limits>\n#include <functional>')
    text = replace_once(text, 'RandomGeometricGraph(const std::shared_ptr', '''std::function<double(const std::string &, const std::vector<double> &)> paperAction_;
                std::vector<double> paperObservation(const ompl::base::State *center) const;
                RandomGeometricGraph(const std::shared_ptr''')
    path.write_text(text)

    path = target / 'flitstar/src/RandomGeometricGraph.cpp'
    text = path.read_text()
    text = replace_once(text, 'samples_.nearestK(state, numNeighbors_, neighbors);', '''std::size_t paperK = numNeighbors_;
                        if (paperAction_)
                        {
                            const double psi = paperAction_("K", paperObservation(state->raw()));
                            if (!std::isfinite(psi) || psi < 3.0 || psi > 15.0)
                                throw std::runtime_error("Paper psi outside [3,15]");
                            const auto q = std::max<std::size_t>(2u, countSamplesInInformedSet());
                            paperK = static_cast<std::size_t>(std::ceil(radiusFactor_ * psi *
                                (1.0 + 1.0 / dimension_) * std::log(static_cast<double>(q))));
                        }
                        samples_.nearestK(state, paperK, neighbors);''')
    marker = '            void RandomGeometricGraph::setSamplingBias(double probability)'
    extra = (Path(__file__).parent / 'cpp/observation.inc').read_text()
    text = replace_once(text, marker, extra + '\n' + marker)
    path.write_text(text)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'build/overlay')
    print(prepare(parser.parse_args().output.resolve()))
