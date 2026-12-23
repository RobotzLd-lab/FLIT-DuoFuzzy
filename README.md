<h1 align="center">FLIT* with DuoFuzzy-DDPG</h1>

<p align="center">
  <strong>Fuzzy Learning Informed Trees (FLIT*) for high-dimensional motion planning</strong>
</p>

<p align="center">
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy/"><img src="figures/readme/badges/website.svg" alt="Project website"></a>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy/#results"><img src="figures/readme/badges/experiments.svg" alt="Interactive experiments"></a>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy/#video"><img src="figures/readme/badges/video.svg" alt="Video"></a>
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy/#paper"><img src="figures/readme/badges/paper.svg" alt="Paper"></a>
  <br>
  <a href="#how-it-works"><img src="figures/readme/badges/actors.svg" alt="2 fuzzy actors"></a>
  <a href="#models-and-code"><img src="figures/readme/badges/models.svg" alt="trained models"></a>
  <a href="#simulation"><img src="figures/readme/badges/simulation.svg" alt="12 simulation tasks"></a>
  <a href="#physical-robots"><img src="figures/readme/badges/robots.svg" alt="2 robot platforms"></a>
</p>

<p align="center">
  <img src="figures/readme/policy-response.gif" width="920" alt="As the local invalid-sample ratio rises from 10% to 20%, the model increases the sampling batch from 137 to 158 and reduces the neighbor multiplier from 1.777 to 1.483.">
</p>

At each step, a motion planner must decide **how many states to sample** and **how many neighbors to check**. Both decisions affect how much computation remains for improving the path.

FLIT\* uses rejected samples to inform both decisions. **B-Net** sets the size of the next batch. **K-Net** scales the number of neighbors to query at a vertex. Both are Takagi–Sugeno–Kang (TSK) fuzzy actors trained with **Deep Deterministic Policy Gradient (DDPG)**. They share rewards when the planner finds or improves a path.

[Installation](#dependencies-and-installation) · [Simple usage](#simple-usage) · [Method](#how-it-works) · [Experiments](#experiments) · [Models and code](#models-and-code) · [FAQ](#faq) · [Manuscript](#manuscript) · [Citation](#citation)

## Dependencies and installation

### Get the project

```sh
git clone https://github.com/RobotzLd-lab/FLIT-DuoFuzzy.git
cd FLIT-DuoFuzzy
```

**To try the policy below**, use Python 3.9 or newer from the repository root. The example runs on the CPU with the Python standard library. For a smaller download, save just [the example model](models/rules/flit_fe14ef6e.model) under `models/rules/` and keep its [metadata](models/rules/flit_fe14ef6e.model.json) alongside it.

### Set up the training environment

Create a virtual environment for NumPy, SciPy, and PyTorch. The version constraints are in [requirements.txt](requirements.txt).

```sh
python -m venv .venv
```

| Platform | Activate the environment |
| --- | --- |
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

```sh
python -m pip install -r requirements.txt
python -m ddpg_training --help
```

### Native planner and training prerequisites

The [CMake build](ddpg_training/CMakeLists.txt) targets a companion OMPL/PDT research workspace. The public checkout includes the planner sources, training scripts, and model exports. Full training and native benchmarks also require the following components.

| Component | Expected setup |
| --- | --- |
| Toolchain | C++17 compiler, CMake 3.10 or newer, Python 3 |
| Libraries | Boost, Eigen3, OpenSSL, ODE, and system threads |
| OMPL | Local installation under `install/ompl` with the `ompl-1.5` include layout |
| PDT | Source tree at `ompl/pdt` and matching build at `ompl/pdt/build-fuzzy` |
| Training helpers | Companion `paper_training` package providing `agent` and `prepare` |

The Python requirements cover the numerical libraries. The companion workspace and helper package must be supplied separately.

The public presets keep the dimension, domain bounds, planning objective, goal type and collision resolution. Native runs require a local PDT context with the query, collision geometry, time budget and free volume. Set `FLIT_SCENE_FILE` to that JSON file. Batch visualization scripts that load a list of cases use `FLIT_CASES_FILE`. The standalone policy example needs neither file.

## Simple usage

### Try the two actors

The animation above uses [`flit_fe14ef6e.model`](models/rules/flit_fe14ef6e.model). Hold the global invalid-sample ratio **G** at 0.10 and the informed-set volume proxy **I** at 0.50. Vary the local ratio **L** for both actors together to isolate its effect. During planning, each actor measures its own local ratio.

| Local invalid samples | Next batch, B | Neighbor multiplier, ψ<sub>K</sub> |
| ---: | ---: | ---: |
| 10% | 137 | 1.777× |
| 20% | 158 | 1.483× |
| 30% | 140 | 1.454× |

The orange curve shows the continuous batch output. The displayed batch size rounds it to the nearest integer. The green curve shows the multiplier applied to the planner's base neighbor count.

#### Run the example in Python

This example uses only the Python standard library. Paste the following into a Python notebook or save it as `try_policy.py` in the repository root and run `python try_policy.py`.

```python
import json
import math
from pathlib import Path

model = json.loads(Path("models/rules/flit_fe14ef6e.model").read_text(encoding="utf-8"))

def evaluate(branch, observation):
    actor = model["controllers"][branch]
    scores = []
    for rule in model["rule_order"]:
        score = 0.0
        for axis, label in enumerate(rule):
            center = actor["centers"][axis][label]
            sigma = actor["sigmas"][axis][label]
            score -= 0.5 * ((observation[axis] - center) / sigma) ** 2
        scores.append(score)

    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    values = actor["consequents"]
    return sum(w * v for w, v in zip(weights, values)) / sum(weights)

for local in (0.10, 0.20, 0.30):
    obs = (0.10, local, 0.50)
    batch = math.floor(evaluate("B", obs) + 0.5)
    multiplier = evaluate("K", obs)
    print(f"L={local:.2f}  B={batch}  K multiplier={multiplier:.3f}")
```

Expected output

```text
L=0.10  B=137  K multiplier=1.777
L=0.20  B=158  K multiplier=1.483
L=0.30  B=140  K multiplier=1.454
```

Try changing only the second coordinate in one call to `evaluate`. This lets you explore how a constrained query neighborhood can coexist with a relatively open path.

### Explore the training commands

```sh
python -m ddpg_training preflight --help
python -m ddpg_training train --help
python -m ddpg_training report --help
```

In a configured research workspace, start with `preflight` to build and calibrate the native workers. Use `status` to check readiness, then `train` to start or resume a run. The [command definitions](ddpg_training/__main__.py) document the configuration and output arguments for each stage.

## How it works

### From rejected samples to search decisions

Both branches observe **G**, the fraction of invalid samples among retained records, and **I**, a clipped estimate of the informed region's volume relative to the planning domain. Their third signal comes from different parts of the search.

| | B-Net | K-Net |
| --- | --- | --- |
| When it acts | The planner needs a new batch | A vertex requests neighbors |
| Local signal | Mean invalid fraction around the best path's states | Invalid fraction around the query vertex |
| Before the first path | Uses the start neighborhood | Uses the current query neighborhood |
| Output | Number of new samples | Multiplier for the neighbor query |

### Inside the fuzzy policy

Each actor assigns three Gaussian membership values to each of its three inputs. The **27 rules** cover every combination of low, medium, and high membership. Each rule contributes a learned value, weighted by its normalized firing strength.

<table>
  <tr>
    <td align="center"><strong>B-Net · Batch size</strong></td>
    <td align="center"><strong>K-Net · Neighbor multiplier</strong></td>
  </tr>
  <tr>
    <td><img src="figures/paper/b-net-tensor.png" alt="Trained B-Net tensor and defuzzified sample batch size" width="290"></td>
    <td><img src="figures/paper/k-net-tensor.png" alt="Trained K-Net tensor and defuzzified neighbor multiplier" width="290"></td>
  </tr>
</table>

#### Complete planner architecture

<p align="center">
  <a href="figures/paper/fuzzy-policy-overview.png"><img src="figures/paper/fuzzy-policy-overview.png" alt="FLIT* architecture, from valid and invalid samples to two fuzzy policies, shared-reward DDPG, and robot experiments" width="920"></a>
  <br>
  <sub>FLIT* overview from Figure 1 of the manuscript. Select the figure to see it at full resolution.</sub>
</p>

### Shared rewards, separate decision times

A new batch may stay active across many neighbor queries. When the planner validates its first path or finds a shorter one, both actors receive credit for that event. Each actor discounts the reward from the time it made its own decision. In Figure 2, the first path credits B₁ and K₂. B₁ acted earlier, so it receives a smaller discount weight.

Each branch trains with its own critic and replay buffer. The [reward implementation](ddpg_training/src/objective.py) handles the decision intervals, and the [DDPG agent](ddpg_training/src/agent.py) manages actor and critic updates.

<p align="center">
  <img src="figures/paper/shared-reward-timeline.png" alt="Timeline showing how the initial path and a later improvement credit B-Net and K-Net decisions at different delays" width="650">
  <br>
  <sub>Figure 2. The same path event credits the active B-Net and K-Net decisions according to their individual delays.</sub>
</p>

## Experiments

### Simulation

The manuscript compares FLIT\* with RRT-Connect, Informed RRT\*, PRM\*, BIT\*, AIT\*, EIT\*, and FIT\*. Each planner ran **100 times per task** across four geometries in 4D, 8D, and 16D. FLIT\* found a path in all **1,200 runs** and achieved the lowest median time to the first path and lowest median final cost on each of the 12 tasks.

#### Median results by trial group

The table reports FLIT\* medians from Table III of the manuscript. Unsolved trials count as infinite time and cost. The group numbers follow the row order in the paper.

| Group | Dimension | Budget (s) | First path (s) | Initial cost | Final cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4D | 2.5 | 0.0177 | 1.2866 | 0.4857 |
| 1 | 8D | 3.5 | 0.0117 | 2.1237 | 0.6795 |
| 1 | 16D | 5.0 | 0.0177 | 3.4753 | 2.3171 |
| 2 | 4D | 1.5 | 0.0705 | 1.5215 | 1.3236 |
| 2 | 8D | 6.0 | 0.1169 | 2.4983 | 1.8955 |
| 2 | 16D | 12.0 | 0.3490 | 5.2767 | 3.5035 |
| 3 | 4D | 2.0 | 0.0288 | 1.8688 | 0.9446 |
| 3 | 8D | 2.5 | 0.0315 | 2.7083 | 1.7116 |
| 3 | 16D | 3.0 | 0.0402 | 3.9800 | 2.6269 |
| 4 | 4D | 1.5 | 0.0100 | 1.1236 | 0.7546 |
| 4 | 8D | 3.0 | 0.0150 | 1.5185 | 0.9038 |
| 4 | 16D | 6.0 | 0.0231 | 2.5108 | 2.0347 |

#### Performance over time

<p align="center">
  <a href="figures/paper/simulation-benchmarks.png"><img src="figures/paper/simulation-benchmarks.png" alt="Simulation results for 12 tasks, with success rate and median best path cost plotted over time" width="920"></a>
  <br>
  <sub>Figure 5. Success rate and best path cost for all eight planners. Select the figure for the full-resolution plots.</sub>
</p>

#### Obstacle geometries in 2D

<p align="center">
  <img src="figures/readme/benchmark-layouts.png" alt="Four 2D layouts with start and goal positions" width="900">
</p>

### Physical robots

Each planner ran **50 trials per platform**. The time budgets were 5 s for the 12D system and 8 s for the 14D system.

| Platform | Metric | EIT\* | FIT\* | FLIT\* |
| --- | --- | ---: | ---: | ---: |
| 12D | Paths found | 14/50 | 34/50 | **47/50** |
| | Median cost (rad) | 24.25 | 23.22 | **21.24** |
| 14D | Paths found | 19/50 | 19/50 | **32/50** |
| | Median cost (rad) | 36.98 | 32.86 | **31.29** |

FLIT\* reached a **94%** success rate on the 12D system and **64%** on the 14D system. Both rates exceeded the best baseline by 26 percentage points. Robot path costs use successful trials only and sum the joint-space distances between consecutive configurations.

#### Robot motion sequences and path costs

<p align="center">
  <a href="figures/paper/physical-robot-results.png"><img src="figures/paper/physical-robot-results.png" alt="Real-robot motion sequences and success-rate and path-cost comparisons for the two platforms" width="850"></a>
  <br>
  <sub>Figure 6. Example motions and results from 50 trials per planner and task.</sub>
</p>

#### Interactive robot gallery

<p align="center">
  <a href="https://robotzld-lab.github.io/FLIT-DuoFuzzy/#rx-robots"><img src="figures/flit-robot-experiments.jpg" alt="Open the interactive robot gallery on the FLIT* project website" width="900"></a>
</p>

## Models and code

### Choose an export

| Collection | Files | Stored policy | Interface |
| --- | ---: | --- | --- |
| [Explicit rules](models/rules/) | 4 | JSON with Gaussian centers, widths, and rule outputs | `fuzzy_rules_ddpg_v2` |
| [Binary tables](models/tables/) | 12 | Two 201 × 201 × 201 float32 grids with trilinear interpolation | `fuzzy_ddpg_v1` or `fuzzy_ddpg_v2` |

Use the explicit rules to inspect individual decisions. The table exports precompute the two actor outputs on a regular grid. The [native policy reader](ddpg_training/cpp/policy.h) checks the metadata and loads the table.

| Planner preset | Default export | Metadata |
| --- | --- | --- |
| [Rule-based](configs/planners/default_FLITSTAR_RULES_V2.json) | [`flit_fe14ef6e.model`](models/rules/flit_fe14ef6e.model) | [Rule settings](models/rules/flit_fe14ef6e.model.json) |
| [Table-based](configs/planners/default_FLITSTAR.json) | [`flit_a798f2fd.bin`](models/tables/flit_a798f2fd.bin) | [Table settings](models/tables/flit_a798f2fd.bin.json) |

When switching models, set `tensorFile` to the export path and match `modelInterface` to the companion JSON's `inference_contract`. Keep that JSON beside the model. Filenames are stable export IDs.

The planner uses **1.001** for both the RGG multiplier (`rgg_eta`) and `radiusFactor`. Binary tables use the eight-byte `FLITDP01` header. Use the matching reader in this release.

### Repository guide

| Start here | What to look for |
| --- | --- |
| [FLITstar.h](FLITstar.h) · [FLITstar.cpp](FLITstar.cpp) | Planner interface and search loop |
| [Graph and queues](flitstar/) | Sampling, graph construction, and forward and reverse search |
| [Training](ddpg_training/src/training.py) · [Replay](ddpg_training/src/replay.py) | Episode processing, replay buffers, and training state |
| [Table export](ddpg_training/src/tables.py) | Grid construction, metadata, and inference checks |
| [Planner presets](configs/planners/) · [Profiles](configs/contexts/) | Model selection and numerical settings |
| [Visualization](visualization/) · [Figures](figures/) | 2D experiments, plots, and source data |

## FAQ

**Why can a larger batch coincide with a smaller neighbor multiplier?**

A high rejection rate can justify sampling more states while limiting the cost of unsuccessful connection checks. Each actor uses its own local observations.

**How does the multiplier become a neighbor count?**

The planner scales a graph-size-dependent base count by the K-Net output, rounds up, and caps the result at the number of available vertices. The same multiplier can produce different counts as the graph grows.

**Why does the policy take three inputs even on a 14D robot?**

The inputs summarize sampling outcomes and the informed region. Robot dimension changes how the planner represents and checks configurations. Each fuzzy actor still receives three scalars.

**What can I run with a fresh clone?**

The [policy example](#simple-usage) and command-line help work with Python alone. For full training, see the [native workspace requirements](#dependencies-and-installation).

## Manuscript

**[Duo-Branch Fuzzy System via DDPG with Shared Rewards for Batch and Neighbor Decisions in Motion Planning](https://robotzld-lab.github.io/FLIT-DuoFuzzy/assets/FLIT.pdf?v=02f86aebddc3)**

Liding Zhang, Jiawen Hu, Teng Sun, Fan Wu, Zhenshan Bing, Jian Huang, Zhonghua Miao, and Alois Knoll

[Read the PDF](https://robotzld-lab.github.io/FLIT-DuoFuzzy/assets/FLIT.pdf?v=02f86aebddc3) · [Explore the experiments](https://robotzld-lab.github.io/FLIT-DuoFuzzy/#results)

Figures 1, 2, 5, and 6 and the simulation results in Table III come from the manuscript. The reported measurements are from the original experiments and have not been rerun with the current defaults. The opening animation uses the exported policy linked in [Simple usage](#simple-usage).

## Citation
