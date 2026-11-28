# SONAPSE-ONEIRIS: Multiplexed Neural Memory Grafts and Cooperative Connectomes for Continuous Computational Imagination

## Abstract

Five interacting recurrent populations predicted action-conditioned motion from observed transition memories. In a synthetic arena, three evaluation seeds gave a goal-hit rate of 57.3% for three-step planning and 100.0% for reactive action. Resetting recurrent predictions increased position error. Long autonomous rollouts accumulated drift. These findings establish a causal role for the model in generating trajectories and give a negative result for the principal external-transfer question.

## Research question

Can continuous recurrent imagination improve external decisions when the planning model receives only present observations and remembered transitions? Secondary questions concern memory retrieval, communication capacity, regulation and adaptation. HYPOTHESES.md maps H1 through H12 to the experimental contrasts. Several contrasts address only a narrower proxy.

## Related work

Wilson and McNaughton (1994) measured hippocampal ensemble reactivation during sleep. Ha and Schmidhuber (2018) trained predictive world models for control. Ramsauer et al. (2020) related continuous associative retrieval to attention. ONEIRIS uses these as computational motivations. No physiological signal or biological recording appears in the primary dynamics experiment.

## Architecture

EMC retrieves six-channel transition records. ARC integrates goal displacement, pixel error and EMC state. CEC integrates goal, action and regulatory input. COG receives the previous IC state and estimates future goal distance. IC combines all four messages with the current position and action. Independent GRU populations retain twelve activations each. Their interpolation rates are 0.80, 0.55, 0.75, 0.85 and 1.0 for EMC, ARC, CEC, COG and IC respectively.

## Mnemonic and spectral grafts

A distance in learned key space and a learned salience term determine normalized retrieval weights. The direct path transmits the weighted transition. The second path mixes a bank across sampled cosine carriers, correlates against each carrier, then applies a learned linear demixer. At adequate bandwidth the recovered content duplicates the direct summary before its linear transform. This redundancy is an important alternative explanation for small hybrid effects.

## Recurrent sensory prediction

A bounded residual head maps IC activation into the next position. A separately supervised separable intensity decoder maps position to 16 by 16 pixels. A centroid encoder returns image inconsistency to the recurrent model. Providing observed coordinates makes perception unusually easy and limits the scope of claims about vision. One moving body and one target constitute the trained world.

## Training and evaluation

The demonstration used 300 Adam updates, batches of 48, eight observed transitions and four autonomous prediction steps per training trajectory. Spatial MSE, foreground-weighted decoder error and goal-distance regression contributed separately. No future observation was fed into an autonomous step. The five-way architecture comparison used 40 updates, batches of 24 and fresh models per seed. It has a different training budget from the demonstration. Samples and update counts were paired, while parameter counts and wall time differed.

## Embodied protocol

Before each decision, the planning policy simulates five constant-action branches of depth three. It scores final distance and learned value, executes the first action, then adds the verified transition to memory. Reactive control chooses the axis of largest current goal displacement. The privileged reference uses true transitions with the same finite candidate set. It can lose to a reactive policy. Each seed contributes 32 matched arenas and 24 decisions per arena. Success means entering a radius of 0.14 at least once.

## Memory and capacity

Contextual episodic cue completion achieved 0.734 recall versus 0.391 for content-only matching. Query context is informative by construction. At 16 concurrent streams the six-channel source reconstruction MSE reached 0.01832. With half-sample DCT sampling the sixteenth carrier vanishes at bandwidth 16. The failure follows from the carrier allocation.

## Ablation results

Mean 12-step position MSE was 0.10048 for the recurrent system, 0.17006 for frame-independent restarts and 0.17842 for persistence. Removing pixel feedback gave 0.10127. These are inference-time interventions in a jointly trained model. The restart condition also loses the current predicted position.

## Comparative architectures

At 40 updates the five-population model had position MSE 0.14543 versus 0.10657 for the GRU. Their parameter counts were 9,082 and 8,722. The standard RNN, LSTM and frozen reservoir are reported individually in RESULTS.md. Shared decoder architecture and training data control some confounds. Capacity and update cost differ.

## Developmental and compositional assays

The secondary 64-unit reservoir fits a ridge readout to observed displacements. These assays compare rewiring, error-prioritized replay, peer samples, initialization transfer and an anatomical mask. They do not demonstrate developmental learning in the primary five GRUs. In the compositional probe, a candidate endpoint is scored against coordinates drawn from two memory fragments. Goal-ranking directly optimizes that score and offers limited evidence about creativity.

## Statistical analysis

The unit of pairing is the seed. statistics.json includes individual differences, means, paired standardized differences where defined, and two-sided 95% Student t intervals with two degrees of freedom. Only the architecture comparison retrained the main neural predictor per seed. Other main-model comparisons condition on one trained checkpoint. Intervals are descriptive, sensitive to distributional assumptions and uncorrected for multiple comparisons.

## Computational efficiency

The recorded CPU was ARMv8 (64-bit) Family 8 Model 1 Revision 201, Qualcomm Technologies Inc. Torch used 1 compute thread. The primary comparison trained on 10,560 environment transitions per condition and seed. Five-way model training took a mean of 3.53 s per seed in the short comparison. The planning policy evaluates 15 latent transitions per decision. The ablation code computes both communication paths before masking, so it cannot measure inference speed savings from physically removing either path.

## Negative results and limitations

Across seeds, learned planning reduced goal hits and cumulative reward. Position MSE increased from 0.0118 at four steps to 1.1059 at 128. Position clipping bounds numerical values while permitting substantial trajectory error. Direct and hybrid signals use different payload budgets. No physiological interpretation, visual semantic creativity, high-resolution scene synthesis or general navigation benefit follows from this experiment.

## Supplemental primary-circuit plasticity

A separate online study preserved 365 active candidate-gate edges in five populations. Thirty rewires per structural run raised mean prediction MSE to 0.10007, compared with 0.09970 under fixed topology and the same reward-modulated updates. All three paired seeds worsened. The sparse scale study executed 16 steps at up to 65,536 synthetic units, separately from this trained circuit.

## Prespecified H8 replication

A local protocol committed before execution specified three fresh training seeds, three fresh evaluation seeds and 300 updates per model. Goal hits for planning versus reactive control were seed 103: 52/96 versus 96/96, seed 211: 62/96 versus 96/96, seed 307: 58/96 versus 96/96. Each trained model faced the same 96 evaluation worlds. The prespecified criterion required a positive difference for every model. The observed differences failed that criterion. The shared worlds preclude treating all 288 model-world pairs as independent environmental samples.

## Ethics and reproducibility

The packaged data contain synthetic motion and an attributed anatomical edge list. No participant recordings were collected. The trained dynamics are synthetic and provide no evidence of subjective experience. The manifest preserves package source hash, checkpoint hash, configuration, seeds, machine, software and learning curves. See REPRODUCIBILITY.md for exact commands.

## Future research and conclusion

Pre-register an independent comparison with equal transmitted scalar counts. Separate model error from the bias of holding an action constant for three ticks. Evaluate with multiple trained checkpoints and occluded visual-only observations. In the present task recurrent interactions affected imagined trajectories, while planning with them was less effective than reactive control.

## Primary references

Wilson MA and McNaughton BL. Reactivation of hippocampal ensemble memories during sleep. Science (1994). https://doi.org/10.1126/science.8036517
Ha D and Schmidhuber J. World Models (2018). https://worldmodels.github.io/
Ramsauer H et al. Hopfield Networks is All You Need (2020). https://arxiv.org/abs/2008.02217
Chen BL, Hall DH and Chklovskii DB. Wiring optimization can relate neuronal structure and function (2006). https://doi.org/10.1073/pnas.0506806103
De Domenico M, Porter MA and Arenas A. MuxViz (2015). https://doi.org/10.1093/comnet/cnu038

![Pilot outcomes](pilot.png)
