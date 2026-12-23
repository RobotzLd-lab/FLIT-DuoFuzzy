"""Private DDPG overlay, reusing the audited source-copy and anchor utilities."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from paper_training.prepare import prepare as copy_overlay, replace_once as replace


def prepare(destination):
    destination = Path(destination)
    copy_overlay(destination / 'overlay')
    base = destination / 'overlay/ompl/geometric/planners/informedtrees'
    path = base / 'FLITstar.h'
    text = path.read_text()
    text = replace(text, '            PaperAction paperAction_;', '''            PaperAction paperAction_;
            std::function<void(const std::string &)> ddpgBefore_;
            void setLearnedEnvironment(double volume, double eta) { graph_.ddpgFreeVolume_ = volume; graph_.ddpgEta_ = eta; }
            void setDDPGBefore(std::function<void(const std::string &)> f) { ddpgBefore_ = f; graph_.ddpgBefore_ = f; }
            std::vector<double> ddpgStatistics() const { return graph_.ddpgLastStats_; }
            std::size_t ddpgSamplingAttempts() const { return graph_.getNumberOfSampledStates(); }
            std::size_t ddpgNNCalls() const { return graph_.ddpgNNCalls(); }
            std::size_t ddpgCacheHits() const { return graph_.ddpgCacheHits_; }
            std::size_t ddpgPending() const { return graph_.ddpgPending(); }
            std::function<void(bool, unsigned int)> ddpgBatchCallback_;''')
    # getNumberOfSampledStates is named differently on some OMPL snapshots.
    text = text.replace('graph_.getNumberOfSampledStates()', 'graph_.ddpgAttempts()')
    path.write_text(text)

    path = base / 'src/FLITstar.cpp'
    text = path.read_text()
    text = replace(text, '#include <algorithm>', '#include <algorithm>\n#include "full_grid.h"')
    text = replace(text, '''                for (std::size_t i = 1u; i < fullSegmentCount; ++i)
                    if (!check(i)) return false;''',
                   '                if (!ddpg::fullGridValid(fullSegmentCount,check)) return false;')
    text = replace(text, '''                // Populate the queues.
                expandGoalVerticesIntoReverseQueue();
                expandStartVerticesIntoForwardQueue();''', '''                // Learned queries start only after the fixed initial random batch.
                if (!paperAction_) {
                    expandGoalVerticesIntoReverseQueue();
                    expandStartVerticesIntoForwardQueue();
                }''')
    start = text.index('                if (paperAction_)\n')
    end = text.index('                else if (useOptimizedDeployment_', start)
    text = text[:start] + '''                if (paperAction_)
                {
                    updated_ = false;
                    if (firstTime_) {
                        if (!graph_.addStates(initialBatchSize_, terminationCondition)) return;
                        firstTime_ = false;
                        numSparseCollisionChecksCurrentLevel_ = initialNumSparseCollisionChecks_;
                        numSparseCollisionChecksPreviousLevel_ = 0u;
                        restartReverseSearch();
                        forwardQueue_->clear();
                        expandStartVerticesIntoForwardQueue();
                    }
                    if (terminationCondition) return;
                }
''' + text[end:]
    text = replace(text, '''            // Add new states, also prunes states if enabled. The method returns true if all states have been added.
            if (graph_.addStates(batchSize_, terminationCondition))''', '''            // A B action exists only for an actual adaptive sampling attempt.
            if (terminationCondition) return;
            if (paperAction_) {
                if (ddpgBefore_) ddpgBefore_("B");
                const auto obs = graph_.paperObservation(nullptr);
                const double b = paperAction_("B", obs);
                if (!std::isfinite(b) || b < 20 || b > 200) throw std::runtime_error("Invalid DDPG B");
                setBatchSize(static_cast<unsigned int>(std::floor(b + .5)));
            }
            const bool committed = graph_.addStates(batchSize_, terminationCondition);
            if (ddpgBatchCallback_) ddpgBatchCallback_(committed, batchSize_);
            if (committed)''')
    # Remove the inherited per-solution stdout logging in this private runtime.
    text = replace(text, 'if (!useOptimizedDeployment_ || trainningModeOn_)\n                    std::cout',
                   'if (!paperAction_ && (!useOptimizedDeployment_ || trainningModeOn_))\n                    std::cout')
    path.write_text(text)

    path = base / 'flitstar/State.h'
    text = replace(path.read_text(), '            public:\n', '            public:\n                bool ddpgRandom_{true};\n')
    path.write_text(text)
    path = base / 'flitstar/RandomGeometricGraph.h'
    text = replace(path.read_text(), '                std::vector<double> paperObservation', '''                std::function<void(const std::string &)> ddpgBefore_;
                double ddpgFreeVolume_{1.0}, ddpgEta_{1.001};
                std::size_t ddpgAttempts() const { return numSampledStates_; }
                std::size_t ddpgNNCalls() const { return numNearestNeighborCalls_; }
                std::size_t ddpgPending() const { return newSamples_.size(); }
                mutable std::size_t ddpgCacheHits_{0};
                void ddpgRefresh() const;
                mutable bool ddpgReady_{false};
                mutable std::size_t ddpgTag_{0}, ddpgValidSize_{0}, ddpgInvalidSize_{0};
                mutable double ddpgCost_{std::numeric_limits<double>::quiet_NaN()};
                mutable std::vector<std::shared_ptr<State>> ddpgValid_, ddpgInvalid_;
                mutable std::vector<double> ddpgLastStats_;
                std::vector<double> paperObservation''')
    path.write_text(text)
    path = base / 'flitstar/src/RandomGeometricGraph.cpp'
    text = path.read_text()
    original = (ROOT / 'paper_training/cpp/observation.inc').read_text()
    text = replace(text, original, (ROOT / 'ddpg_training/cpp/observation.inc').read_text())
    text = replace(text, '                startStates_.emplace_back(start);',
                   '                start->ddpgRandom_ = false;\n                startStates_.emplace_back(start);')
    text = replace(text, '                goalStates_.emplace_back(goal);',
                   '                goal->ddpgRandom_ = false;\n                goalStates_.emplace_back(goal);')
    text = replace(text, '                            const double psi = paperAction_("K", paperObservation(state->raw()));',
                   '''                            if (ddpgBefore_) ddpgBefore_("K");
                            const double psi = paperAction_("K", paperObservation(state->raw()));''')
    text = replace(text, '''                            const auto q = std::max<std::size_t>(2u, countSamplesInInformedSet());
                            paperK = static_cast<std::size_t>(std::ceil(radiusFactor_ * psi *
                                (1.0 + 1.0 / dimension_) * std::log(static_cast<double>(q))));''', '''                            ddpgRefresh();
                            const double q = std::max(2.0, double(ddpgValid_.size()));
                            paperK = std::min<std::size_t>(samples_.size(), static_cast<std::size_t>(std::ceil(
                                ddpgEta_ * std::exp(1.0) * psi * (1.0 + 1.0 / dimension_) * std::log(q))));''')
    text = replace(text, "                // If the neighbors cache of the vertex isn't up to date, update it.",
                   "                if (state->neighbors_.first == tag_) ++ddpgCacheHits_;\n                // If the neighbors cache of the vertex isn't up to date, update it.")
    # Existing size_t subtraction can underflow with pruned endpoints.
    old = '''                return std::count_if(samples.begin(), samples.end(),
                                     [this](const auto &sample) { return !canBePruned(sample); }) -
                       startStates_.size() - goalStates_.size();'''
    text = replace(text, old, '''                return std::count_if(samples.begin(), samples.end(),
                    [this](const auto &s) { return s->ddpgRandom_ && !canBePruned(s); });''')
    path.write_text(text)
    # v1 callers remain guarded at psi>=3 by their policy/runtime contract;
    # v2 explicitly permits psi>=1 with the identical neighbor-count formula.
    graph = base / 'flitstar/src/RandomGeometricGraph.cpp'
    text = graph.read_text().replace('psi < 3.0 || psi > 15.0', 'psi < 1.0 || psi > 15.0')
    text = text.replace('Paper psi outside [3,15]', 'Paper psi outside [1,15]')
    graph.write_text(text)
    # Queue bookkeeping revision: an existing edge already owns its incoming
    # cache entry. Re-registering it creates stale duplicates after removal.
    forward = base / 'flitstar/src/ForwardQueue.cpp'
    text = forward.read_text()
    old = '''                    queue_.insert({key, element});
                }

                // Add it to the cache in the target state.
                edge.target->addToSourcesOfIncomingEdgesInForwardQueue(edge.source);'''
    new = '''                    queue_.insert({key, element});
                    edge.target->addToSourcesOfIncomingEdgesInForwardQueue(edge.source);
                }'''
    text = replace(text, old, new)
    # pop() must copy the edge before erasing its owning queue node.
    text = text.replace('modifiedQueue_ = true;', 'modifiedQueue_ = true; modifiedEffortCache_ = true;')
    text = replace(text, '''                // this call updates the cached minimum effort
                cachedMinEdgeEffort_ = getMinEffortToCome();''',
                   '                // Minimum effort is needed only by an explicit query (multiquery search).')
    start=text.index('unsigned int ForwardQueue::getMinEffortToCome() const')
    before,section=text[:start],text[start:]
    section=section.replace('if (cacheQueueLookup_ && !modifiedQueue_)',
        'if (cacheQueueLookup_ && !modifiedQueue_ && !modifiedEffortCache_)',1)
    section=section.replace('cachedMinEdgeEffort_ = 0;', 'cachedMinEdgeEffort_ = 0; modifiedEffortCache_ = false;',1)
    section=section.replace('cachedMinEdgeEffort_ = minEdgeEffort;',
        'cachedMinEdgeEffort_ = minEdgeEffort; modifiedEffortCache_ = false;',1)
    text=before+section
    forward.write_text(text)
    queue_header=base/'flitstar/ForwardQueue.h'
    text=queue_header.read_text().replace('bool modifiedQueue_ = true;',
        'bool modifiedQueue_ = true;\n                mutable bool modifiedEffortCache_ = true;')
    queue_header.write_text(text)
    state = base / 'flitstar/src/State.cpp'
    text = state.read_text()
    text = text.replace('const std::vector<std::weak_ptr<State>> State::getSourcesOfIncomingEdgesInForwardQueue()',
                        'const std::vector<std::weak_ptr<State>> &State::getSourcesOfIncomingEdgesInForwardQueue()')
    old = '''                if (incomingCollisionCheckResolution_.find(source->getId()) == incomingCollisionCheckResolution_.end())
                {
                    return 0u;
                }
                else
                {
                    return incomingCollisionCheckResolution_[source->getId()];
                }'''
    text = replace(text, old, '''                const auto it = incomingCollisionCheckResolution_.find(source->getId());
                return it == incomingCollisionCheckResolution_.end() ? 0u : it->second;''')
    state.write_text(text)
    header = base / 'flitstar/State.h'
    text = header.read_text().replace('const std::vector<std::weak_ptr<State>> getSourcesOfIncomingEdgesInForwardQueue()',
                                     'const std::vector<std::weak_ptr<State>> &getSourcesOfIncomingEdgesInForwardQueue()')
    header.write_text(text)
    flit = base / 'src/FLITstar.cpp'
    text = flit.read_text().replace('(paperAction_ && segmentCount == fullSegmentCount)',
        '(paperAction_ && (segmentCount == fullSegmentCount || (numChecks > 0u && numChecks <= 63u)))')
    flit.write_text(text)
    from ddpg_training.scripts.benchmark_source import prepare_benchmark
    prepare_benchmark(ROOT, destination)
    from ddpg_training.scripts.report_source import prepare_report
    prepare_report(ROOT, destination)
    return destination


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    print(prepare(p.parse_args().output))
