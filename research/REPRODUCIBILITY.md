# Reproducibility

Run from the repository root after installation in README.md. models/demo.scx contains the 300-update seed-11 model and optimizer. configs/compact.yaml recreates the training configuration. Training resumes exactly at saved update boundaries in the tested CPU environment. File-level SCX identity can differ because the container includes metadata. Unit tests compare the restored tensors and training curves.

Run `python -m sonapse_oneiris benchmark --profile pilot --output results/reproduction`, then `python -m sonapse_oneiris export-report --run results/reproduction`. All 28 experiment identifiers use paired seeds 11, 29 and 47. Runtime fields vary. results/full-pilot is the primary evidence, results/pilot contains the earlier 16-protocol run. Each manifest specifies the package source digest at run start, the checkpoint SHA-256, hardware and versions. Source digests include non-experimental modules, so later observatory and reporting additions change the digest.

Use `python -m scripts.build_demo` to rebuild the bundled observed dataset, single-agent primary trace, and offline playback from the checkpoint. Use `python -m scripts.channel_controls` for matched scalar budgets. The empirical endpoint is entering a radius of .14 at least once in 24 decisions, after eight warm-up actions. Each policy gets the same initial worlds. Seed-level inference conditions on one trained checkpoint except in ONE-001.

The test partition uses a separate generator namespace. The researcher can inspect it. There is no cryptographically sealed evaluation service. The automated parameter search uses validation only. Research search and benchmark runs write progress after each completed candidate or condition group and resume from an explicit output directory. The source digest rejects mismatched benchmark resumes. Copy a working experiment directory before manually changing it.


Additional suites run as `python -m scripts.supplement` (eight sensory feedback conditions and sparse scale profiles) and `python -m scripts.plasticity_study` (candidate-gate rewiring in primary populations). `python -m sonapse_oneiris demo` records a separate validation episode with adaptive lookahead, all five imagined candidate trajectories, external verification and online updates to a working readout.

Run `python -m scripts.vision_study` to train the 16×16 pixel encoder on 19,200 synthetic frames and compare coordinate, centroid and learned visual inputs. The predictor sees no further frames during the twelve autonomous steps. Results are in results/vision.csv.

The full pilot replay in results/reproduction matches all 303 original condition-seed records on their non-timing scientific metrics. It also records the Git revision and process memory statistics. The subsequent H8 replication uses independent training seeds and fresh held-out worlds. Its local protocol was committed before execution. Run `python -m scripts.h8_replication` to resume or repeat that study. See H8_REPLICATION.md for per-model outcomes.
