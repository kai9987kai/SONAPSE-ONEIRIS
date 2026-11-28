# Architecture decisions

## Observation boundary

Arena owns velocity, drag, wind, boundary response, random generator and scoring. An external transition supplies a position, action and observed displacement. Imagination receives a frozen history and current position. Only the oracle reference clones the simulator. The visible Gaussian is an external teaching target. Internally generated pixels come from a learned separable decoder. Supplying position is a deliberate simplifying assumption.

## Five recurrent populations

| Population | Incoming quantities | Local update rate | Downstream effect |
|---|---|---:|---|
| EMC | learned direct and spectral summaries | .80 | memory features for regulation and imagination |
| IC | position, action, goal offset, pixel residual, other populations | 1.00 | predicted position and next COG input |
| CEC | goal offset, action, ARC | .75 | goal-conditioned IC drive |
| ARC | goal offset, sensory residual, EMC | .55 | regulated CEC and IC drive |
| COG | goal offset, candidate action, previous IC | .85 | neural distance estimate and IC drive |

Each population has separate GRU gates, hidden state and weights. The rate interpolates between old state and GRU output. Gradients traverse both local recurrence and cross-population projections. Squared trajectory, goal-distance and decoder losses train the cooperative model. There is one shared optimizer. Global per-tick neuron budgets and role-specific online local plasticity are outstanding.

## Memory and channels

The observed transition bank has six scalars per item. Softmax attention uses the negative squared distance of learned query and key embeddings plus a learned priority. The direct path returns a weighted average. Pulse encoding mixes each feature across cosine carriers at half-sample times. Correlation reconstructs each stream, then a trainable matrix maps a weighted sum to the message. The model receives both six-dimensional summaries. At 16 carriers with 16 samples, the highest carrier is numerically zero. The matched-channel control compares an alternative allocation that includes DC. Independent runs preserve that failed condition.

The primary runtime uses synchronous differentiable tensor communication. Bus implements ordered delayed delivery for the studio. The studio routes both demultiplexed six-scalar blocks through this bus before EMC updates; changing delay changes the delivered neural input. Its traffic counter measures these interface packets. They exclude recurrent multiply-adds and other internal tensor transfers.

## Mnemonic cell assay

Archive stores a content vector, context, trace, confidence, salience, age, reconstruction error and a consolidated vector. The 15 family scores are explicit in memory.py. Retrieval can restrict to observed provenance. Consolidation in this assay repeatedly averages an initially identical latent, so its unperturbed behavior is a valuable equivalent baseline. The standalone archive serves the memory comparison. The primary model instead learns its retrieval keys end-to-end.

## Synthetic organelle catalogue

Compartments.update has 12 numerical outputs and a provenance compartment. With anchor a, contextual input c, feedback f, hypothetical input b, previous consolidation z, residual e=tanh(a-f) and gate g=sigmoid(abs(e)-abs(a-c)), it calculates:

| Compartment | Output |
|---|---|
| Associative dendrite | tanh(c+z) |
| Anchor soma | tanh(.8a+.2z) |
| Spectral dendrite | tanh(real(rFFT(c))) |
| Feedback | tanh(f+e) |
| Temporal continuity | tanh(.8z+.2f) |
| Provenance | supplied parent identifiers |
| Novelty | abs(e) |
| Counterfactual | tanh(b-z) |
| Error correction | e |
| Arbitration | g |
| Compression | tanh(mean(c)) |
| Consolidation | .9z+.1tanh(a) |
| Interference suppression | tanh(c)(1-g) |

These are inspectable software candidates. Their system-level efficacy has not been established.

## Regulation, development and control

Studio adaptive regulation computes twelve bounded proxies, each a .75/.25 exponential average. regulator.py defines the target signals and their signed contributions to the next regulation gain. The primary pilot uses the learned ARC with fixed gain. The developmental reservoir uses bounded 64-node topology, stable indices and logged remove/add events. Anatomical experiments use an electrical-layer induced subgraph with synthetic signed weights and a synthetic recurrence equation.

## Checkpoint contract and recovery

The official SCX reader verifies atomic HDF5 checkpoints using decoded-size limits. Regions and abstract edges expose one recurrent weight block for each population. The extension sonapse.oneiris v1 stores exact model tensors, named Adam moments, configuration, update number and learning curves. Generic tools can inspect the projection. ONEIRIS reconstructs full GRU dynamics from the extension. A seed derived from the update index regenerates each training batch. Resume the most recent working checkpoint with identical settings and an equal or larger update count. Interrupted progress after the last checkpoint must be recomputed. Interactive branches are in-memory snapshots. Studio export is an inspection trace.



## Hierarchical recall and external conditioning

The library projects its provenance ledger into sensory, working, episodic, semantic, procedural, spatial, temporal, prospective, counterfactual and imagined views. Semantic summaries group position quadrants. Procedural summaries estimate mean displacement for each action, separately by source. Consolidating five futures stores the selected trajectory as prospective and the alternatives as counterfactual. All five carry imagined provenance.

The optional ONNX interface accepts a bounded two-layer visual encoder, checks its graph and tensor contract, and reconstructs the supported operations into a local CPU runtime. The adapter accounts for external image count, file digest and execution time. Install onnx and onnxruntime to execute `python -m scripts.local_encoder --export`. The main pilot has no such dependency.
