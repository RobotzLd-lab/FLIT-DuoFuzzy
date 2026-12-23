"""Adapt the original PDT benchmark without changing FIT/EIT search code."""
from pathlib import Path

from paper_training.prepare import replace_once as replace


def prepare_benchmark(root, destination):
    text = (root / 'ompl/pdt/src/experiments/src/benchmark.cpp').read_text()
    text = replace(text, '#include "pdt/utilities/get_best_cost.h"', '''#include "pdt/utilities/get_best_cost.h"
#include <ompl/geometric/planners/informedtrees/FITstar.h>
#include <ompl/geometric/planners/informedtrees/EITstar.h>
#include <fstream>
#include <random>
#include <unordered_map>
#include "policy.h"
#include "measure.h"
#define FLITstar DDPGFLITstar
#define flitstar ddpgflitstar
#include "ompl/geometric/planners/informedtrees/FLITstar.h"
#undef flitstar
#undef FLITstar
using DDJSON = nlohmann::json;
std::unordered_map<const ompl::base::Planner *, DDJSON> ddpgObservations;''')
    text = replace(text, '// Function to check if the ProblemDefinitions', '''std::tuple<std::shared_ptr<ompl::base::Planner>, pdt::common::PLANNER_TYPE, pdt::time::Duration>
createDDPGPlanner(const std::shared_ptr<pdt::config::Configuration> &config,
    const std::shared_ptr<pdt::planning_contexts::BaseContext> &context,
    const std::shared_ptr<const ddpg::Policy> &policy, const std::string &name) {
  const auto key = "planner/" + name + "/options";
  const auto ctx = "context/" + context->getName();
  for (const std::string field : {"dimensions", "boundarySideLengths", "collisionCheckResolution"})
    if (config->get<DDJSON>(ctx+"/"+field) != policy->metadata().at("scene").at(field))
      throw std::runtime_error("DDPG model/context mismatch: "+field);
  const auto opts = config->get<DDJSON>(key);
  if (!opts.value("useKNearest",false) || !opts.value("useAdaptiveBatchSize",false) ||
      opts.value("trainningModeOn",true) || opts.value("useOptimizedDeployment",true) ||
      opts.value("enablePathShortcuts",true) || opts.value("samplingBias",1.0) != 0.0 ||
      opts.value("initialBatchSize",0) != 200 || opts.value("numInitialCollisionChecks",0) != 1 ||
      !opts.value("enablePruning",false) || opts.value("trackApproximateSolutions",true) ||
      opts.value("learnedKAfterFirstSolution",false) || opts.value("paperBiasBeforeFirstSolution",false) ||
      opts.value("useExpandedBatchPolicy",false) || opts.value("radiusFactor",0.0)!=1.001)
    throw std::runtime_error("DDPG planner options differ from training");
  pdt::time::CumulativeTimer timer; timer.start();
  auto planner=std::make_shared<ompl::geometric::DDPGFLITstar>(context->getSpaceInformation());
  planner->setProblemDefinition(context->instantiateNewProblemDefinition()); timer.stop();
  planner->setName(name); planner->setTrainningMode(false); planner->setUseOptimizedDeployment(false);
  planner->setUseKNearest(true); planner->setUseAdaptiveBatchSize(true); planner->enablePruning(true);
  planner->setInitialNumberOfSparseCollisionChecks(1); planner->setInitialBatchSize(200);
  planner->setRadiusFactor(1.001); planner->setSamplingBias(0); planner->setEnablePathShortcuts(false);
  planner->trackApproximateSolutions(false);
  const bool fixed = config->contains("experiment/ddpgFixed") && config->get<bool>("experiment/ddpgFixed");
  const auto address=planner.get(); ddpgObservations[address]=DDJSON::array();
  planner->setPaperAction([policy, fixed, address](const std::string &kind,const std::vector<double> &obs) {
    const double action=fixed ? (kind=="B" ? 110.0 : 9.0) : policy->action(kind,obs);
    ddpgObservations.at(address).push_back({kind,obs,address->ddpgStatistics()});
    return action;
  });
  return {planner,pdt::common::PLANNER_TYPE::FLITSTAR,timer.duration()};
}

// Function to check if the ProblemDefinitions''')
    text = replace(text, '  // Print some basic info about this benchmark.', '''  // Experimental preparation is outside the timed planner factory/setup.
  std::shared_ptr<const ddpg::Policy> ddpgPolicy;
  for (const auto &name : config->get<std::vector<std::string>>("experiment/planners")) {
    if (name == "default_FLITSTAR") {
      if (config->contains("planner/"+name+"/fuzzyModelFile"))
        throw std::runtime_error("Remove historical fuzzyModelFile for DDPG tensor deployment");
      ddpgPolicy=std::make_shared<ddpg::Policy>(config->get<std::string>("planner/"+name+"/tensorFile"));
    }
  }
  // Print some basic info about this benchmark.''')
    text = replace(text, '  // May the best planner win.', '''  std::mt19937 ddpgOrderRng(static_cast<unsigned int>(ompl::RNG::getSeed()));
  if (!config->contains("experiment/ddpgSeeds")) {
    std::mt19937 seedRng(static_cast<unsigned int>(ompl::RNG::getSeed()) ^ 0x6d2b79f5u);
    std::vector<unsigned int> seeds;
    while (seeds.size()<config->get<std::size_t>("experiment/numRuns")) {
      const auto seed=seedRng();
      if (seed && std::find(seeds.begin(),seeds.end(),seed)==seeds.end()) seeds.push_back(seed);
    }
    config->add<std::vector<unsigned int>>("experiment/ddpgSeeds",seeds);
  }
  // May the best planner win.''')
    text = replace(text, '    std::random_shuffle(plannerNames.begin(), plannerNames.end());',
                   '    std::shuffle(plannerNames.begin(), plannerNames.end(), ddpgOrderRng);')
    text = replace(text, '      std::tie(planner, plannerType, factoryDuration) = plannerFactory.create(plannerName);', '''      std::tie(planner, plannerType, factoryDuration) = plannerName == "default_FLITSTAR" ?
          createDDPGPlanner(config,context,ddpgPolicy,plannerName) : plannerFactory.create(plannerName);''')
    anchor='        // Compute the duration we have left for solving.'
    text = replace(text, anchor, '''        const auto ddpgSeeds=config->get<std::vector<unsigned int>>("experiment/ddpgSeeds");
        if (i >= ddpgSeeds.size()) throw std::runtime_error("Incomplete DDPG evaluation seed panel");
        const auto ddpgSeed=ddpgSeeds[i];
        if (plannerName=="default_FLITSTAR") planner->as<ompl::geometric::DDPGFLITstar>()->setLocalSeed(ddpgSeed);
        else if (plannerType==pdt::common::PLANNER_TYPE::FITSTAR) planner->as<ompl::geometric::FITstar>()->setLocalSeed(ddpgSeed);
        else if (plannerType==pdt::common::PLANNER_TYPE::EITSTAR) planner->as<ompl::geometric::EITstar>()->setLocalSeed(ddpgSeed);
        else throw std::runtime_error("DDPG benchmark supports FLIT, FIT and EIT only");
        DDJSON ddpgRaw=DDJSON::array();
        ompl::base::Cost ddpgLastCost(std::numeric_limits<double>::infinity());
        logger.addMeasurement(pdt::time::seconds(0),ddpgLastCost);
''' + anchor)
    text = replace(text, 'pdt::time::seconds(context->getMaxSolveDuration() - querySetupDuration);',
                   'std::max(0.0, pdt::time::seconds(context->getMaxSolveDuration() - querySetupDuration));')
    text = replace(text, '          planner->solve(maxSolveDuration);', '          if (maxSolveDuration>0) planner->solve(maxSolveDuration);')
    old='''          logger.addMeasurement(querySetupDuration + (addMeasurementStart - solveStartTime),
                                pdt::utilities::getBestCost(planner, plannerType));'''
    text = replace(text, old, '''          const auto observedCost=plannerName=="default_FLITSTAR" ?
              planner->as<ompl::geometric::DDPGFLITstar>()->bestCost() : pdt::utilities::getBestCost(planner,plannerType);
          const auto observedAt=pdt::time::Clock::now();
          const auto observedTime=querySetupDuration+(observedAt-solveStartTime);
          ddpgRaw.push_back({ddpg::seconds(observedTime),std::isfinite(observedCost.value()) ? DDJSON(observedCost.value()) : DDJSON(nullptr)});
          if (observedTime<=context->getMaxSolveDuration()) {
            ddpgLastCost=observedCost; logger.addMeasurement(observedTime,observedCost);
          }''')
    start=text.index('        // Get the final runtime.')
    end=text.index('        // Add this run to the log',start)
    text=text[:start]+'''        const auto totalDuration=querySetupDuration+(pdt::time::Clock::now()-solveStartTime);
        const auto problem=planner->getProblemDefinition();
        const auto finalCost=problem->hasExactSolution() ? problem->getSolutionPath()->cost(context->getObjective()) :
            context->getObjective()->infiniteCost();
        const auto finalObservedTime=querySetupDuration+(pdt::time::Clock::now()-solveStartTime);
        ddpgRaw.push_back({ddpg::seconds(finalObservedTime),std::isfinite(finalCost.value()) ? DDJSON(finalCost.value()) : DDJSON(nullptr)});
        if (finalObservedTime<=context->getMaxSolveDuration()) ddpgLastCost=finalCost;
        logger.addMeasurement(context->getMaxSolveDuration(),ddpgLastCost);
        // Validate after timing, uniformly for all planners; invalid paths abort the experiment.
        if (problem->hasExactSolution() && !problem->getSolutionPath()->check())
          throw std::runtime_error("Returned path failed full validation: "+plannerName);
        {
          std::ofstream out((experimentDirectory/"ddpg_records.jsonl").string(),std::ios::app);
          DDJSON row={{"planner",plannerName},{"run",i},{"query",j},{"seed",ddpgSeed},
              {"setup_seconds",querySetupDuration.count()},{"actual_seconds",ddpg::seconds(totalDuration)},{"raw",ddpgRaw}};
          if (plannerName=="default_FLITSTAR") {
            row["observations"]=ddpgObservations.at(planner.get()); ddpgObservations.erase(planner.get());
          }
          if (!out) throw std::runtime_error("Cannot save native DDPG records");
          out<<row.dump()<<'\\n'; if (!out) throw std::runtime_error("Incomplete native DDPG records");
        }

''' + text[end:]
    text = replace(text,'  // Generate the statistic.', '''  if (config->contains("experiment/skipReport") && config->get<bool>("experiment/skipReport")) return 0;
  // Generate the statistic.''')
    (destination / 'paper_benchmark.cpp').write_text(text)
