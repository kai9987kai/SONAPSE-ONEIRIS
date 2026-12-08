# SONAPSE-ONEIRIS

An offline research observatory for studying whether remembered transitions and recurrent internal rollouts improve external action selection. The trained demonstration imagines the motion of a point in a bounded inertial arena. Five separately observable recurrent populations exchange learned signals. A CPU can execute the full demonstration.

**Pilot finding.** Across 96 paired synthetic navigation episodes, reactive control reached the goal 96 times and imagined planning reached it 55 times. The recurrent model predicted short trajectories better than the restart control. Its long rollouts drifted. See [the paper](research/PAPER.pdf), [all conditions](research/RESULTS.md), and [requirement coverage](docs/MASTER_PROMPT_AUDIT.md).

A prespecified follow-up trained three additional models and compared each with the reactive policy on the same 96 fresh worlds. Planning reached the goal in 52, 62 and 58 worlds respectively. Reactive control reached it in all 96. See [replication protocol and results](research/H8_REPLICATION.md).

## Open the laboratory

Open **web/index.html** directly to play a bundled 25-frame recording with no installation. To change the model or operate the live controls, start the local backend from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pip install -e . --no-deps
.\.venv\Scripts\python -m sonapse_oneiris smoke
.\.venv\Scripts\python -m sonapse_oneiris dashboard --port 8765
```

Visit http://127.0.0.1:8765 and use **Single step** to predict without new external input. **Observe action** queries the arena. Select source slots and change an action after **Save branch** to compare alternative futures. **Return to branch** restores imagined state. The external arena and event ledger keep their own clocks. **Memory library** exposes observed and generated records. The optional local file and capture controls map sensory samples to two coordinates. The model was trained on simulated positions. Captured media are outside its training distribution.

## Live policy arena

Open **Policy arena** on the local dashboard. The default **Paired comparison** gives the reactive controller and the planner identical starting observations, wind, inertia and goal. Each takes one real simulator action per tick. Solid tracks show observed motion. Dashed branches show what the planner predicted before its latest action. Use **One tick** to inspect a decision, or **Run** to follow the comparison. The arena has its own state and run record.

![The two controllers approaching the goal on seed 159](docs/policy-arena.png)

**Manual flight** lets you steer the point. **Reactive pursuit** steers along the largest coordinate gap to the goal. **Imagined pursuit** ranks five constant-action futures and executes the first action of its preferred branch. Set the world seed and a horizon of 1–12 ticks, then select **Start new run**. Each run supports up to 96 observed ticks per controller.

**Forecast calibration** holds the chosen action through each forecast window. The model predicts every position before the first observation arrives. The chart groups observed errors by forecast lead and compares them with predicting the starting position throughout the window. Each new window lets you change the action. The map shows the frozen forecast, observed trail and current error segment.

**Export run** saves the checkpoint fingerprint, settings, actions, predictions and outcomes. **Replay file** reconstructs each recorded tick on the same checkpoint and checks its measurements before loading the run. A verified recording can continue from its last tick. The original studio session files still load through **Load session**.

The CPU calibration check used 12 seeded validation worlds, five consecutive eight-tick windows per world, and each of the five actions once per world. At lead one, mean position error was 0.086 for the model and 0.098 for persistence. At lead eight, it was 0.534 and 1.127 respectively. These measurements describe constant-action forecasts from the bundled checkpoint. See [per-world measurements](results/arena-calibration.json).

```powershell
python -m scripts.arena_calibration --output results/my-arena-calibration.json
```

## Reproduce and explore

```powershell
python -m sonapse_oneiris train --config configs/compact.yaml --output models/working.scx
python -m sonapse_oneiris train --config configs/compact.yaml --output models/working.scx --resume models/working.scx
python -m sonapse_oneiris demo
python -m sonapse_oneiris imagine --checkpoint models/demo.scx --steps 64
python -m sonapse_oneiris experiment --id ONE-004 --seeds 11,29,47
python -m sonapse_oneiris benchmark --profile pilot --output results/my-pilot
python -m sonapse_oneiris research --budget-minutes 5
python -m sonapse_oneiris verify
python -m sonapse_oneiris export-report --run results/my-pilot
python -m scripts.channel_controls
python -m pytest -q
```

The live backend uses one Torch compute thread. Set a different dashboard port if another service already occupies 8765. Installation requires a Python build with available Torch wheels. The runtime requires no cloud credentials. The SCX reference wheel ships under its original MIT licence. The anatomical edge list has its own database licences in datasets/celegans.

## Reading the repository

- [Architecture and model equations](docs/ARCHITECTURE_DECISIONS.md)
- [Upstream source audit](docs/UPSTREAM_REPOSITORY_AUDIT.md) and [compatibility decisions](docs/REUSE_AND_COMPATIBILITY.md)
- [Scientific foundations](docs/SCIENTIFIC_FOUNDATIONS.md) and [experiment protocols](docs/EXPERIMENTS.md)
- [Negative results](research/NEGATIVE_RESULTS.md), [limitations](research/LIMITATIONS.md), and [reproduction](research/REPRODUCIBILITY.md)
- [All requested capabilities, outstanding work and roadmap](docs/MASTER_PROMPT_AUDIT.md)

The instruments view exposes single-neuron interventions, editable source memories, training curves and five counterfactual trajectories. Goal fields set the desired endpoint for the next step. Save and load a session to replay its controls against the matching checkpoint.

The primary experiments use learned recurrent dynamics. The developmental comparisons use a separate ridge-readout reservoir. The 12 discrete environment variants are available for transfer studies. Published pilot scores concern the continuous arena and specified component assays.

