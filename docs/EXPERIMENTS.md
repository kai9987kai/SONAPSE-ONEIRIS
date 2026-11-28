# Experiment protocols

Each command `python -m sonapse_oneiris experiment --id ONE-NNN --seeds 11,29,47` executes all conditions below. Raw JSON and CSV retain condition and seed measurements. The design is exploratory. For comparative studies the operational success criterion is a favorable paired mean on the named outcome. An interval crossing zero leaves the direction unresolved. Thresholds do not constitute preregistered proof. Capacity, intervention, and horizon sweeps characterize response curves without a universal success threshold.

| ID | Question and independent variable | Outcome, controls and expected failure |
|---|---|---|
| 001 | Does specialization help under equal updates? Five populations vs RNN, GRU, LSTM and frozen ESN | Position MSE. Same histories, decoder design and optimizer budget; trainable counts differ. Short training can favor simpler models. |
| 002 | Which memory scores recover a clean item from a noisy cue? Fifteen cell rules | Exact source ID recall, content error, Brier score. Same 64 items; informative context can dominate. |
| 003 | Does the pulse path alone carry sufficient context? Direct vs pulse | Rollout MSE. Same trained checkpoint and actions; post-training lesion changes distribution. |
| 004 | Does adding a pulse path help? Direct, hybrid and attention | Position and frame MSE; redundant summaries and unequal payloads can explain apparent benefit. |
| 005 | Where do sampled carriers interfere? 1, 2, 4, 8, 16 streams | Source MSE at 96 transmitted floats. Orthogonality fails at the highest carrier. |
| 006 | Does maintaining autoregressive state help? Recurrent, restart and persistence | Predicted positions and frames, fixed history. Restart also removes accumulated displacement. |
| 007 | Does returning decoded pixels improve stability? Pixel feedback vs disabled | MSE and terminal drift. Biased centroid decoding can accumulate errors. Supplemental eight-mode comparison in results/feedback.csv. |
| 008 | Can cues survive interference before recall? 0, 32 or 96 intervening items | Source recall, error and calibration. Bounded storage can evict targets; delay is measured in insertions. |
| 009 | Can two coordinate fragments specify a new target? Direct vs hybrid candidate rollouts | Goal MSE and valid novel endpoints on new episodes. The task has no semantic objects. |
| 010 | Does goal ranking outperform random candidate selection? | Valid novel endpoints and distinct bins from the same five candidate sequences. The ranking sees the explicit goal metric. |
| 011 | Does neural regulation affect prediction? ARC output gain one vs zero | Paired spatial MSE. Represents a causal lesion, not a comparison of learned exploration policies. |
| 012 | Are five alternative action predictions accurate? Intervene on each action from equal copied starting histories | One-step MSE vs persistence. Short horizon misses later collisions. |
| 013 | Does mental simulation improve behavior? Planning, reactive and finite privileged lookahead | Goal hits, reward and prediction error. Constant-action branches can bias the planner. |
| 014 | Does generated rehearsal improve prediction? Repeated observed samples vs predicted labels on later inputs | Held-out displacement MSE. Secondary reservoir and model bias. |
| 015 | Does changing synaptic topology help? Frozen vs up to 12 rewires | Held-out displacement error and mutation count. Few changed edges may yield negligible effects. |
| 016 | Are high residuals better replay examples? Select 24 high vs low observed residuals | Equal-sample readout refit, held-out error. High errors can emphasize noise. |
| 017 | Does transferring a learned readout help adaptation? Cold vs inherited readout | Equal 12 gradient steps on 16 new samples. The feature map is shared and pretraining has a cost. |
| 018 | Does a reset cause lasting error? Reset hidden state at midpoint vs intact rollout | Position MSE and terminal drift. The coordinate trajectory survives reset. |
| 019 | How sensitive is recall to channel bandwidth? 2, 4, 8, 16, 32 samples | Rollout MSE, identical carrier allocation; aliasing at low bandwidth. |
| 020 | Does reducing available reservoir capacity degrade prediction? 32 active vs full 64 | Held-out error and edges. This static capacity control is a proxy for resource competition. |
| 021 | How much learned content is lost to new memories? Associative vs contextual score across insertions | Same cue assay as 008, interpreted as archive interference. No independent replication is implied. |
| 022 | Does consolidating generated labels help the readout? Observed rehearsal vs generated consolidation | Same surrogate training contrast as 014. Reported separately for traceability; does not add independent evidence. |
| 023 | Which pathways affect generated motion? Five population lesions, graft disconnection, creative-gain zero and persistence | Identical initialized model and observed bank. A lesion can impair calibration without proving specialization. |
| 024 | Does anatomical connectivity improve this surrogate task? Electrical-layer mask vs undirected equal-edge random graph | Ridge readout error with identical feature size. Degree sequence and geometry differ. |
| 025 | Does selecting rewired lineages help? Fixed vs validation-selected mutant | Four additional candidate fits and validation scoring, held-out error. Compute differs. |
| 026 | Do generated spatial and pixel channels agree? Learned image vs external target image | Centroid error against known current position. This tests only visual/spatial consistency. |
| 027 | Does the autonomous model remain accurate? 4, 16, 64, 128 steps | Position MSE, pixel MSE, terminal drift. Boundary clipping can conceal instability. |
| 028 | Does exchanging observations improve a peer readout? Local rehearsal vs independent peer samples | Equal-sized fit, held-out displacement MSE. Novel training samples confound specifically cooperative benefit. |

The main rollout assays use 32 parallel arenas and default horizon 12. ONE-013 runs 24 decisions after eight exploratory interactions. ONE-001 trains fresh models for 40 updates. Cue completion scores 64 queries for each history. The secondary reservoir uses 128 training, 96 validation and 128 evaluation transitions (some conditions fit subsets); experiments.py, development.py and composition.py define the exact sampling order. The matched-wire control measures independent vectors with a query selected after transmission and a common scalar budget. Its alternative DC carrier is a diagnostic follow-up to the original capacity failure.

