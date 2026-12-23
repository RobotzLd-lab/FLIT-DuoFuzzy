#include <ompl/base/ScopedState.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/objectives/PathLengthOptimizationObjective.h>
#include <ompl/geometric/planners/informedtrees/FLITstar.h>
#include <nlohmann/json.hpp>
#include "../../ompl/pdt/src/factories/learned_flit/core_v1/policy.h"
namespace ddpg { using Policy=pdtlearned::Policy; }
#include "measure.h"
#include "pdt/factories/context_factory.h"
#include <chrono>
#include <iostream>
#include <random>
#include <array>
#include <set>
#include <stdexcept>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b-a).count();
}
struct Deadline : std::exception {};

int main(int argc, char **argv) {
    std::ostream protocol(std::cout.rdbuf());
    std::cout.rdbuf(std::cerr.rdbuf());
    ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
    try {
        if (argc==2 && std::string(argv[1])=="--clock-test") {
            const auto ns=std::chrono::nanoseconds(600000000);
            const auto mixed=std::chrono::duration<double>(.1)+std::chrono::nanoseconds(500000000);
            protocol<<json({{"nanoseconds_as_seconds",ddpg::seconds(ns)},
                {"mixed_duration_as_seconds",ddpg::seconds(mixed)}}).dump()<<std::endl;
            return 0;
        }
        if (argc == 3) {
            ddpg::Policy policy(argv[2]);
            if (std::string(argv[1]) == "--calibrate") {
                std::mt19937 rng(20261114); std::uniform_real_distribution<double> u(0, 1);
                std::vector<std::vector<double>> inputs(20000, std::vector<double>(3));
                for (auto &row : inputs) for (auto &x : row) x = u(rng);
                json result;
                volatile double sink = 0;
                for (const std::string kind : {"B", "K"}) {
                    std::vector<double> means;
                    for (int pass = 0; pass < 4; ++pass) {
                        const auto t = Clock::now();
                        for (const auto &row : inputs) sink += policy.action(kind, row);
                        if (pass) means.push_back(seconds(t, Clock::now())/inputs.size());
                    }
                    result[kind+"_passes"] = means;
                    std::sort(means.begin(), means.end()); result[kind+"_lookup_seconds"] = means[1];
                }
                result["inputs"] = 20000; result["warmup_passes"] = 1; result["timed_passes"] = 3;
                protocol << result.dump() << std::endl; return 0;
            }
            if (std::string(argv[1]) == "--lookup") {
                json inputs; std::cin >> inputs; json output = json::array();
                for (const auto &row : inputs) {
                    const auto obs = row.get<std::vector<double>>();
                    output.push_back({policy.continuous("B", obs), policy.continuous("K", obs)});
                }
                protocol << output.dump() << std::endl; return 0;
            }
            throw std::runtime_error("Unknown worker command");
        }
        std::string line;
        if (!std::getline(std::cin, line)) throw std::runtime_error("Missing episode request");
        const auto cfg = json::parse(line);
        const auto scene = cfg.at("scene"), settings = cfg.at("planner");
        const bool modeled = cfg.at("mode") == "train";
        const bool fixed = cfg.value("fixed", false);
        const bool record = cfg.value("trace", true);
        const double H = scene.at("maxTime");
        const double psiMinimum = cfg.contains("action_bounds") ? cfg.at("action_bounds").at("K").at(0).get<double>() : 3.0;
        if (psiMinimum != 1.0 && psiMinimum != 3.0) throw std::runtime_error("Unsupported action bounds");
        double cB = 0, cK = 0;
        if (modeled) {
            cB = cfg.at("calibration").at("B_lookup_seconds");
            cK = cfg.at("calibration").at("K_lookup_seconds");
            if (!(cB > 0 && cK > 0 && std::isfinite(cB) && std::isfinite(cK)))
                throw std::runtime_error("Missing native lookup calibration");
        }
        const auto dimension = scene.at("dimensions").get<unsigned int>();
        if (dimension == 0 || scene.at("start").size() != dimension ||
            scene.at("goal").size() != dimension || scene.at("boundarySideLengths").size() != dimension ||
            !(H > 0 && std::isfinite(H)) || !(scene.at("free_volume").get<double>() > 0))
            throw std::runtime_error("Invalid external planning context");
        std::shared_ptr<ddpg::Policy> table;
        if (!modeled && !fixed && cfg.at("mode") != "geometry") table = std::make_shared<ddpg::Policy>(cfg.at("table").get<std::string>());
        const auto seed = cfg.at("seed").get<unsigned int>();
        const std::string nativeConfig=cfg.at("native_context_config");
        const char *args[]={"ddpg_worker","-c",nativeConfig.c_str()};
        auto contextConfig=std::make_shared<pdt::config::Configuration>(3,args);
        ompl::RNG::setSeed(seed);
        pdt::factories::ContextFactory contextFactory(contextConfig);
        auto context=contextFactory.create(scene.at("name").get<std::string>());
        std::vector<std::string> contextKeys{"type", "dimensions", "goalType", "start", "goal", "boundarySideLengths",
             "maxTime", "collisionCheckResolution"};
        for (const auto& field : scene.value("context_fields", std::vector<std::string>{}))
            contextKeys.push_back(field);
        for (const auto& key : contextKeys)
            if (contextConfig->get<json>("context/"+scene.at("name").get<std::string>()+"/"+key) != scene.at(key))
                throw std::runtime_error("Worker native context mismatch: "+key);
        if (scene.contains("freeSpaceVolume") && contextConfig->get<json>("context/"+scene.at("name").get<std::string>()+"/freeSpaceVolume") != scene.at("free_volume"))
            throw std::runtime_error("Worker native free-area mismatch");
        const auto objectiveName=contextConfig->get<std::string>("context/"+scene.at("name").get<std::string>()+"/objective");
        if (contextConfig->get<json>("objective/"+objectiveName+"/type") != scene.at("objective"))
            throw std::runtime_error("Worker objective mismatch");
        auto si=context->getSpaceInformation();
        auto space=context->getStateSpace();
        if (space->getDimension()!=dimension) throw std::runtime_error("Native dimension mismatch");
        if (cfg.at("mode") == "geometry") {
            json states = json::array(), motions = json::array();
            for (const auto &row : cfg.at("probe_states")) {
                ompl::base::ScopedState<> state(space);
                for (unsigned j=0; j<dimension; ++j) state[j]=row.at(j).get<double>();
                states.push_back(si->isValid(state.get()));
            }
            for (const auto &pair : cfg.at("probe_motions")) {
                ompl::base::ScopedState<> from(space), to(space);
                for (unsigned j=0; j<dimension; ++j) {
                    from[j]=pair.at(0).at(j).get<double>(); to[j]=pair.at(1).at(j).get<double>();
                }
                motions.push_back(si->checkMotion(from.get(),to.get()));
            }
            protocol << json({{"dimension",space->getDimension()},{"states",states},{"motions",motions}}).dump() << std::endl;
            return 0;
        }
        // Same timed factory boundary as PDT: planner + new problem + binding.
        const auto factoryStart = Clock::now();
        auto planner = std::make_shared<ompl::geometric::FLITstar>(si);
        auto problem=context->instantiateNewProblemDefinition();
        planner->setProblemDefinition(problem);
        double setupSeconds = seconds(factoryStart, Clock::now());
        planner->setTrainningMode(false); planner->setUseOptimizedDeployment(false);
        planner->setUseKNearest(true); planner->setUseAdaptiveBatchSize(true);
        planner->setEnablePathShortcuts(false); planner->setSamplingBias(0);
        planner->setRadiusFactor(settings.at("radiusFactor"));
        planner->setLearnedEnvironment(scene.at("free_volume"), settings.at("rgg_eta"));
        planner->enablePruning(settings.at("enablePruning"));
        planner->setInitialBatchSize(settings.at("initialBatchSize"));
        planner->setInitialNumberOfSparseCollisionChecks(settings.at("numInitialCollisionChecks"));
        if(settings.contains("initialSuboptimalityFactor"))
            planner->setSuboptimalityFactor(settings.at("initialSuboptimalityFactor").get<double>());
        planner->trackApproximateSolutions(false);
        // B/K handlers are installed before setup (setup currently makes no NN queries).
        Clock::time_point begun;
        double excluded=0, modeledLookup=0, observationSeconds=0, policySeconds=0;
        unsigned long seq=0, Bcalls=0, Kcalls=0, batchStartAttempts=0;
        double decisionTime=0, observationStart=0; unsigned long decisionSeq=0;
        Clock::time_point observationWall;
        json trace=json::array(), solutions=json::array(), batches=json::array();
        std::vector<std::shared_ptr<ompl::geometric::PathGeometric>> paths;
        bool solving=false;
        const auto active = [&]() { return setupSeconds + (solving ? seconds(begun, Clock::now()) : 0) - excluded + modeledLookup; };
        planner->setDDPGBefore([&](const std::string &kind) {
            if (!solving) throw std::runtime_error("Unexpected learned query during setup");
            if (active() >= H) throw Deadline();
            if (kind=="B") batchStartAttempts=planner->ddpgSamplingAttempts();
            decisionTime = active(); decisionSeq = ++seq;
            observationStart = decisionTime; observationWall = Clock::now();
        });
        planner->setPaperAction([&](const std::string &kind, const std::vector<double> &obs) {
            observationSeconds += seconds(observationWall, Clock::now());
            const auto processing = Clock::now();
            const bool deadlineBeforeAction = active() >= H;
            if (deadlineBeforeAction) throw Deadline();
            const auto stats = planner->ddpgStatistics();
            double value;
            if (modeled) {
                protocol << json({{"event","decision"},{"kind",kind},{"seq",decisionSeq},
                    {"time",decisionTime},{"observation",obs},{"statistics",stats}}).dump() << std::endl;
                if (!std::getline(std::cin, line)) throw std::runtime_error("Controller disconnected");
                const auto reply = json::parse(line);
                if (reply.at("seq").get<unsigned long>() != decisionSeq) throw std::runtime_error("Decision ID mismatch");
                value = reply.at("action").get<double>();
                const double blocked = seconds(processing, Clock::now());
                excluded += blocked; policySeconds += blocked;
                modeledLookup += kind == "B" ? cB : cK;
            } else {
                value = fixed ? (kind == "B" ? 110.0 : 9.0) : table->action(kind, obs);
                policySeconds += seconds(processing, Clock::now());
            }
            if (!std::isfinite(value) || value < (kind=="B" ? 20 : psiMinimum) || value > (kind=="B" ? 200 : 15))
                throw std::runtime_error("Invalid DDPG action");
            if (kind == "B") value = std::floor(value+.5);
            // A finished observation/policy may exhaust H: no fake action is logged.
            if (active() >= H) throw Deadline();
            const auto logStart = Clock::now();
            if (record) trace.push_back({{"event","decision"},{"kind",kind},{"seq",decisionSeq},
                {"time",decisionTime},{"observation",obs},{"statistics",stats},{"action",value}});
            if (modeled) excluded += seconds(logStart, Clock::now());
            (kind=="B" ? Bcalls : Kcalls)++;
            return value;
        });
        planner->paperSolutionCallback_ = [&]() {
            const double t=active(); const auto id=++seq;
            const auto logStart=Clock::now();
            const auto path=std::dynamic_pointer_cast<ompl::geometric::PathGeometric>(problem->getSolutionPath());
            solutions.push_back({{"event","solution"},{"seq",id},{"time",t},{"cost",path->length()}});
            paths.push_back(path);
            if (modeled) excluded += seconds(logStart,Clock::now());
        };
        planner->ddpgBatchCallback_ = [&](bool committed, unsigned int requested) {
            const auto logStart=Clock::now();
            batches.push_back({{"seq",++seq},{"committed",committed},{"requested",requested},
                {"time",active()},{"sampling_attempts",planner->ddpgSamplingAttempts()},
                {"batch_id",batches.size()+1},{"accepted",committed ? requested : planner->ddpgPending()},
                {"attempts",planner->ddpgSamplingAttempts()-batchStartAttempts}});
            if (modeled) excluded += seconds(logStart,Clock::now());
        };
        const auto setupStart=Clock::now(); planner->setup();
        setupSeconds += seconds(setupStart,Clock::now()); planner->setLocalSeed(seed);
        begun=Clock::now(); solving=true;
        try {
            if (setupSeconds < H) planner->solve(ompl::base::PlannerTerminationCondition([&]() { return active() >= H; }));
        } catch (const Deadline &) {}
        const double end=active(), wall=setupSeconds+seconds(begun,Clock::now());
        bool valid=true; for (const auto &path : paths) valid &= path->check();
        if (!valid) throw std::runtime_error("A recorded exact path failed full collision validation");
        protocol << json({{"event","done"},{"seq",++seq},{"time",end},{"wall_seconds",wall},
            {"setup_seconds",setupSeconds},{"excluded_seconds",excluded},{"modeled_lookup_seconds",modeledLookup},
            {"policy_seconds",policySeconds},{"observation_seconds",observationSeconds},
            {"B_calls",Bcalls},{"K_calls",Kcalls},{"NN_calls",planner->ddpgNNCalls()},
            {"neighbor_cache_hits",planner->ddpgCacheHits()},{"trace",trace},{"solutions",solutions},{"batches",batches},
            {"valid",valid},{"mode",cfg.at("mode")},{"seed",seed}}).dump() << std::endl;
        return 0;
    } catch (const std::exception &e) {
        protocol << json({{"event","error"},{"message",e.what()}}).dump() << std::endl; return 1;
    }
}
