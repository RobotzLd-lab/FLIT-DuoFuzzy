cmake_minimum_required(VERSION 3.10)
project(paper_flitstar_benchmark LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(WORKSPACE "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(PDT "${WORKSPACE}/ompl/pdt")
set(PDT_BUILD "${PDT}/build-fuzzy")
set(OMPL_INSTALL "${WORKSPACE}/install/ompl")
find_package(PythonInterp 3 REQUIRED)
find_package(Boost REQUIRED COMPONENTS serialization filesystem system program_options thread atomic)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
find_library(OMPL_LIBRARY ompl PATHS "${OMPL_INSTALL}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(ODE_LIBRARY ode REQUIRED)

execute_process(COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/prepare.py"
    --output "${CMAKE_CURRENT_BINARY_DIR}/generated" RESULT_VARIABLE prepared)
if(NOT prepared EQUAL 0)
    message(FATAL_ERROR "Could not prepare private benchmark source")
endif()
set(GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(PRIVATE_PLANNER "${GENERATED}/overlay/ompl/geometric/planners/informedtrees")
file(GLOB PRIVATE_GRAPH_SOURCES "${PRIVATE_PLANNER}/flitstar/src/*.cpp")
add_library(paper_planner OBJECT "${PRIVATE_PLANNER}/src/FLITstar.cpp" ${PRIVATE_GRAPH_SOURCES})
target_compile_definitions(paper_planner PRIVATE FLITstar=DDPGFLITstar flitstar=ddpgflitstar
    globalBenchmarkAlgorithmResultsCTC=ddpgBaselineResults FLITStartTime=ddpgStartTime
    valueToIndex=ddpgValueToIndex writeJson=ddpgWriteJson readJson=ddpgReadJson rlock=ddpgRlock
    waitForCStage=ddpgWaitForCStage updateTime=ddpgUpdateTime sendMapInfo=ddpgSendMapInfo
    getBatchsizeRatio=ddpgGetBatchsizeRatio sendResInfo=ddpgSendResInfo)
target_include_directories(paper_planner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp" "${GENERATED}/overlay"
    "${OMPL_INSTALL}/include/ompl-1.5" "${EIGEN3_INCLUDE_DIR}"
    "${PDT}/thirdparty/json/include")

add_executable(paper_benchmark "${GENERATED}/paper_benchmark.cpp" $<TARGET_OBJECTS:paper_planner>)
target_compile_definitions(paper_benchmark PRIVATE PDT_EXTRA_EITSTAR_PR
    PDT_EXTRA_GET_BEST_COSTS PDT_EXTRA_GOAL_SPACE PDT_EXTRA_SET_LOCAL_SEEDS)
target_include_directories(paper_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
    "${GENERATED}/overlay" "${OMPL_INSTALL}/include/ompl-1.5"
    "${EIGEN3_INCLUDE_DIR}" "${PDT}/thirdparty/json/single_include" "${PDT}/thirdparty")
foreach(component common config factories planning_contexts objectives obstacles time spaces
        loggers reports pgftikz statistics utilities plotters)
    target_include_directories(paper_benchmark PRIVATE "${PDT}/src/${component}/include")
endforeach()

# Follow the original PDT benchmark link order; all PDT libraries are read-only.
target_link_libraries(paper_benchmark PRIVATE
    "${OMPL_LIBRARY}" Boost::serialization Boost::filesystem Boost::system "${ODE_LIBRARY}"
    "${PDT_BUILD}/src/config/libpdt_config.a"
    "${PDT_BUILD}/src/factories/libpdt_factories.a"
    "${PDT_BUILD}/src/factories/libpdt_learned_flit.a"
    "${PDT_BUILD}/src/planning_contexts/libpdt_planning_contexts.a"
    "${PDT_BUILD}/src/loggers/libpdt_loggers.a"
    "${PDT_BUILD}/src/reports/libpdt_reports.a"
    "${PDT_BUILD}/src/time/libpdt_time.a"
    "${PDT_BUILD}/src/utilities/libpdt_utilities.a"
    Boost::program_options Boost::thread
    "${PDT_BUILD}/src/plotters/libpdt_plotters.a"
    "${PDT_BUILD}/src/pgftikz/libpdt_pgftikz.a"
    "${PDT_BUILD}/src/factories/libpdt_factories.a"
    "${PDT_BUILD}/src/planning_contexts/libpdt_planning_contexts.a"
    "${PDT_BUILD}/src/time/libpdt_time.a"
    "${PDT_BUILD}/src/objectives/libpdt_objectives.a"
    "${PDT_BUILD}/src/obstacles/libpdt_obstacles.a"
    "${PDT_BUILD}/src/factories/libpdt_learned_flit_core.a" OpenSSL::Crypto
    "${PDT_BUILD}/src/spaces/libpdt_spaces.a"
    "${PDT_BUILD}/src/statistics/libpdt_statistics.a"
    "${PDT_BUILD}/src/utilities/libpdt_utilities.a"
    "${PDT_BUILD}/src/config/libpdt_config.a"
    "${OMPL_LIBRARY}" Boost::serialization Boost::filesystem Boost::system "${ODE_LIBRARY}"
    Boost::program_options stdc++fs Boost::atomic Threads::Threads)
set_target_properties(paper_benchmark PROPERTIES BUILD_RPATH "${OMPL_INSTALL}/lib")

# Training reuses the same private graph cache and optional staged K as PDT.
# The existing paper_worker target and installed OMPL are separate.
add_executable(paper_training_worker "${CMAKE_CURRENT_SOURCE_DIR}/cpp/worker.cpp"
    $<TARGET_OBJECTS:paper_planner>)
target_compile_definitions(paper_training_worker PRIVATE DDPG_WORKER
    FLITstar=DDPGFLITstar flitstar=ddpgflitstar
    globalBenchmarkAlgorithmResultsCTC=ddpgBaselineResults FLITStartTime=ddpgStartTime)
target_include_directories(paper_training_worker PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp" "${GENERATED}/overlay"
    "${OMPL_INSTALL}/include/ompl-1.5" "${EIGEN3_INCLUDE_DIR}"
    "${PDT}/thirdparty/json/include")
target_link_libraries(paper_training_worker PRIVATE "${OMPL_LIBRARY}"
    Boost::serialization Boost::filesystem Boost::system "${ODE_LIBRARY}" Threads::Threads)
set_target_properties(paper_training_worker PROPERTIES BUILD_RPATH "${OMPL_INSTALL}/lib")


# The episode worker uses the identical PDT context/objective/collision checker.
get_target_property(DDPG_NATIVE_LIBRARIES paper_benchmark LINK_LIBRARIES)
target_link_libraries(paper_training_worker PRIVATE ${DDPG_NATIVE_LIBRARIES})
target_compile_definitions(paper_training_worker PRIVATE PDT_EXTRA_EITSTAR_PR
    PDT_EXTRA_GET_BEST_COSTS PDT_EXTRA_GOAL_SPACE PDT_EXTRA_SET_LOCAL_SEEDS)
target_include_directories(paper_training_worker PRIVATE "${PDT}/thirdparty/json/single_include" "${PDT}/thirdparty")
foreach(component common config factories planning_contexts objectives obstacles time spaces
        loggers reports pgftikz statistics utilities plotters)
    target_include_directories(paper_training_worker PRIVATE "${PDT}/src/${component}/include")
endforeach()

# Exercise the actual private queue implementation without running a planner.
add_executable(paper_queue_check "${CMAKE_CURRENT_SOURCE_DIR}/cpp/queue_check.cpp" $<TARGET_OBJECTS:paper_planner>)
get_target_property(DDPG_WORKER_INCLUDES paper_training_worker INCLUDE_DIRECTORIES)
get_target_property(DDPG_WORKER_DEFINITIONS paper_training_worker COMPILE_DEFINITIONS)
get_target_property(DDPG_WORKER_LIBRARIES paper_training_worker LINK_LIBRARIES)
target_include_directories(paper_queue_check PRIVATE ${DDPG_WORKER_INCLUDES})
target_compile_definitions(paper_queue_check PRIVATE ${DDPG_WORKER_DEFINITIONS})
target_link_libraries(paper_queue_check PRIVATE ${DDPG_WORKER_LIBRARIES})
set_target_properties(paper_queue_check PROPERTIES BUILD_RPATH "${OMPL_INSTALL}/lib")

# Keep PDT report generation; fix only compilation/error reporting and optional PNG conversion.
add_library(ddpg_report_impl OBJECT "${GENERATED}/pdt_base_report.cpp")
get_target_property(DDPG_NATIVE_INCLUDES paper_benchmark INCLUDE_DIRECTORIES)
target_include_directories(ddpg_report_impl PRIVATE ${DDPG_NATIVE_INCLUDES})
target_sources(paper_benchmark PRIVATE $<TARGET_OBJECTS:ddpg_report_impl>)
add_executable(benchmark_report "${PDT}/src/experiments/src/benchmark_report.cpp" $<TARGET_OBJECTS:ddpg_report_impl>)
target_include_directories(benchmark_report PRIVATE ${DDPG_NATIVE_INCLUDES})
target_compile_definitions(benchmark_report PRIVATE PDT_EXTRA_EITSTAR_PR PDT_EXTRA_GET_BEST_COSTS PDT_EXTRA_GOAL_SPACE PDT_EXTRA_SET_LOCAL_SEEDS)
target_link_libraries(benchmark_report PRIVATE ${DDPG_NATIVE_LIBRARIES})
set_target_properties(benchmark_report PROPERTIES BUILD_RPATH "${OMPL_INSTALL}/lib")
