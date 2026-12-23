#include <iostream>
#include <stdexcept>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/objectives/PathLengthOptimizationObjective.h>
#include <ompl/geometric/planners/informedtrees/flitstar/ForwardQueue.h>
#include <ompl/geometric/planners/informedtrees/flitstar/State.h>

int main() {
    auto space=std::make_shared<ompl::base::RealVectorStateSpace>(8);
    ompl::base::RealVectorBounds bounds(8); bounds.setLow(-.5); bounds.setHigh(.5); space->setBounds(bounds);
    auto si=std::make_shared<ompl::base::SpaceInformation>(space);
    auto objective=std::make_shared<ompl::base::PathLengthOptimizationObjective>(si);
    using State=ompl::geometric::flitstar::State;
    auto a=std::make_shared<State>(si,objective),b=std::make_shared<State>(si,objective);
    for(unsigned j=0;j<8;++j) {
        a->raw()->as<ompl::base::RealVectorStateSpace::StateType>()->values[j]=0;
        b->raw()->as<ompl::base::RealVectorStateSpace::StateType>()->values[j]=.1;
    }
    a->setCurrentCostToCome(ompl::base::Cost(0));
    ompl::geometric::flitstar::ForwardQueue queue(objective,space);
    for(unsigned j=0;j<1000;++j) queue.insertOrUpdate({a,b});
    const auto updates=b->getSourcesOfIncomingEdgesInForwardQueue().size();
    if(queue.size()!=1 || updates!=1) throw std::runtime_error("Duplicate incoming cache registration");
    const auto full=space->validSegmentCount(a->raw(),b->raw());
    queue.peek(1.0);
    if(queue.getMinEffortToCome()!=full) throw std::runtime_error("Lazy minimum effort after peek is stale");
    b->setIncomingCollisionCheckResolution(a,1);
    queue.updateIfExists({a,b}); queue.peek(1.0);
    if(queue.getMinEffortToCome()!=full-1) throw std::runtime_error("Minimum effort cache was not invalidated");
    queue.remove({a,b});
    if(queue.size()!=0 || !b->getSourcesOfIncomingEdgesInForwardQueue().empty())
        throw std::runtime_error("Stale incoming cache after removing an edge");
    queue.insertOrUpdate({a,b}); queue.rebuild();
    if(queue.size()!=1 || b->getSourcesOfIncomingEdgesInForwardQueue().size()!=1)
        throw std::runtime_error("Cache invariant broken by rebuild");
    queue.pop(1.0);
    if(!queue.empty() || !b->getSourcesOfIncomingEdgesInForwardQueue().empty())
        throw std::runtime_error("Stale incoming cache after pop");
    queue.insertOrUpdate({a,b}); queue.clear();
    if(!queue.empty() || !b->getSourcesOfIncomingEdgesInForwardQueue().empty())
        throw std::runtime_error("Stale incoming cache after clear");
    std::cout << "{\"repeated_updates\":1000,\"incoming_entries\":" << updates
              << ",\"remove_pop_rebuild_clear_passed\":true,\"lazy_effort_cache_passed\":true}\n";
}
