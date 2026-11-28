# Upstream repository audit

Authenticated GitHub access located all twenty repositories. Pinned tree identifiers, sampled source and test paths, symbol inventories, license API fields and candidate checkpoint paths are in upstream.json. The sample is selective. Listing a checkpoint confirms its presence only. Runtime compatibility was tested for SCX. Other upstream model weights were not executed.

## Sonapse-LAB

Inspected tree [363681de1942](https://github.com/kai9987kai/Sonapse-LAB/tree/363681de1942d3fd86bfe1d6bc4d35144b8a3a83). GitHub license field: NOASSERTION.

- synapse/_vendor/graftbrain/graftbrain/graft.py — GraftedGraph, _pick, _wire, build
- synapse/_vendor/graftbrain/graftbrain/plasticity.py — PlasticityConfig, GraftPlasticity
- synapse/_vendor/graftbrain/graftbrain/connectomes.py — Connectome, make_proxy, _infer_roles, _subsample, _finish, load_flywire, load_neuprint, load_csv
- synapse/_vendor/graftbrain/tests/test_plasticity.py — engine_api, graph_fixture, canonical_support, test_legacy_is_neutral_and_preserves_shared_torch_rng, test_sparse_modes_share_seeded_directional_budget_and_dormant_isolation, test_router_learns_different_context_gains_and_keeps_detached_telemetry, test_rewire_preserves_directional_budgets_and_resets_only_changed_traces, test_equal_score_order_is_candidate_index_and_schedule_waits_for_warmup
- synapse/_vendor/graftbrain/README.md

Checkpoint candidates: artifacts/tidal_core.pt, synapse/_vendor/expanse/expanse/data/malecns_types.npz.

## SONAPSE-MORPHOGENESIS

Inspected tree [3c1975baac0b](https://github.com/kai9987kai/SONAPSE-MORPHOGENESIS/tree/3c1975baac0b2dc44a40d5be3e561885cb518bf2). GitHub license field: NOASSERTION.

- synapse/_vendor/graftbrain/graftbrain/graft.py — GraftedGraph, _pick, _wire, build
- synapse/_vendor/graftbrain/graftbrain/plasticity.py — PlasticityConfig, GraftPlasticity
- synapse/_vendor/graftbrain/graftbrain/connectomes.py — Connectome, make_proxy, _infer_roles, _subsample, _finish, load_flywire, load_neuprint, load_csv
- synapse/_vendor/graftbrain/tests/test_plasticity.py — engine_api, graph_fixture, canonical_support, test_legacy_is_neutral_and_preserves_shared_torch_rng, test_sparse_modes_share_seeded_directional_budget_and_dormant_isolation, test_router_learns_different_context_gains_and_keeps_detached_telemetry, test_rewire_preserves_directional_budgets_and_resets_only_changed_traces, test_equal_score_order_is_candidate_index_and_schedule_waits_for_warmup
- synapse/_vendor/graftbrain/README.md
- sonapse_morphogenesis/affect/affective_system.py — ExpandedPhysiologyState, to_vector, EthicalStopMonitor, __init__, check, EmergentAffectiveOrganism, __init__, reset

Checkpoint candidates: artifacts/tidal_core.pt, results/morphogenesis/max_mode_2h_campaign/checkpoints/omni_final.npz, results/morphogenesis/max_mode_2h_campaign/checkpoints/omni_latest.npz, results/morphogenesis/registry/checkpoints/ckpt-example-mixed-s7.pt, synapse/_vendor/expanse/expanse/data/malecns_types.npz.

## SONAPSE-RECURSION

Inspected tree [67753d7bd015](https://github.com/kai9987kai/SONAPSE-RECURSION/tree/67753d7bd0156a0722649794a1dad93d6142e768). GitHub license field: MIT.

- sonapse_recursion/grafts.py — Specification, Grafts
- sonapse_recursion/import_connectome.py — import_csv, main
- scripts/build_demo.py — build
- tests/test_field.py — FieldTests
- README.md

Checkpoint candidates: none in the sampled extensions.

## SONAPSE-SCX

Inspected tree [2c836e2b4fd1](https://github.com/kai9987kai/SONAPSE-SCX/tree/2c836e2b4fd18bf5999039e5376dbf1b841b054a). GitHub license field: MIT.

- src/sonapse_scx/checkpoint.py — _category, _strip_integrity, make_delta, summarize_ops, apply_delta, delta_size_bytes, CheckpointStore
- src/sonapse_scx/connectome.py — synapse_schema, _param_schema, state_schema, _jsonable, is_typed_path, Connectome, _core_caps, _sub
- src/sonapse_scx/adapters/neurograft.py — import_neurograft_bundle
- tests/conftest.py — small, hetero
- README.md

Checkpoint candidates: examples/generated/basic_structure.scx, examples/generated/checkpoint_plus10.delta.scx, examples/generated/checkpoint_with_pending_events.scx, examples/generated/complete_embodied.scx, examples/generated/fractal_lazy.scx, examples/generated/genome.scx, examples/generated/genome_materialized.scx, examples/generated/multisoma_graft_structure.scx.

## SONAPSE-SPECTRA

Inspected tree [e8ff99a7609a](https://github.com/kai9987kai/SONAPSE-SPECTRA/tree/e8ff99a7609a09672b93a8bbe21266356b53cb35). GitHub license field: NOASSERTION.

- src/sonapse_spectra/spectral/__init__.py
- src/sonapse_spectra/adapters/cross_graft.py — _canonical_latent_vector, _encode_from_canonical, CrossGraftAdapterRegistry, AetherWireSnapshot, to_aether_wire_snapshot, from_aether_wire_snapshot, apply_zero_gain_residual_bridge
- src/sonapse_spectra/benchmarks/connectome_bio.py — load_larva_connectome_or_offline, generate_connectome_sensorimotor_task, WholeConnectomeSignallingModel, ConventionalGRUBaseline, ConventionalMPNNBaseline
- tests/test_spectral_and_mixers.py — test_magnetic_signed_laplacian_hermitian_and_spectrum_bounds, test_complex_to_real_block_chebyshev_exactness, test_maslov_sneppen_preserves_exact_in_and_out_degrees, test_all_mixer_modes_and_pulse_stability_bounds
- README.md

Checkpoint candidates: checkpoints/pilot_c6_seed101_base.pt, checkpoints/pilot_c6_seed101_post_ai_review.pt, checkpoints/primary_c5_adaptive_seed101.pt.

## SONAPSE-SYMBIOSIS

Inspected tree [973c541d8349](https://github.com/kai9987kai/SONAPSE-SYMBIOSIS/tree/973c541d8349d719298033cda248cb954c4fea32). GitHub license field: NOASSERTION.

- src/sonapse_symbiosis/core/checkpoint.py — state_dict_sha256, SparseTensorDelta, ImmutableCheckpoint, AppendOnlyJournal
- scripts/run_pilot.py — main
- scripts/run_smoke.py — main
- tests/test_transfer_grafting_and_hallucination.py — test_dataset_zero_leakage_and_deterministic_reproducibility, test_lasting_transfer_and_graft_zero_gain_plus_rollback, test_society_matched_monolithic_and_ethical_guard, test_hallucination_study_and_antipode_roundtrip
- README.md

Checkpoint candidates: checkpoints/pilot/pilot_c5_s11.pt, checkpoints/pilot/pilot_c5_s29.pt, checkpoints/pilot/pilot_c7_s11.pt, checkpoints/pilot/pilot_c7_s29.pt, checkpoints/pilot/pilot_society_post_review_s11.pt, checkpoints/pilot/pilot_society_post_review_s29.pt, checkpoints/pilot/pilot_society_s11.pt, checkpoints/pilot/pilot_society_s29.pt.

## NEURO-VIRTUAL

Inspected tree [02d32196504b](https://github.com/kai9987kai/NEURO-VIRTUAL/tree/02d32196504b97a2ea6b32007d2b16e24d14de4a). GitHub license field: MIT.

- src/neuro_virtual/connectome.py — build_tier1_microcircuit, load_larval_drosophila_json, FlyWireImporter, build_synthetic_flywire_scale_proxy, HumanConnectomeManifestImporter, build_synthetic_human_hierarchical_target, SparseConnectomeSimulator, evaluate_connectome_emulation_granularity
- src/neuro_virtual/compat/aether_graft_compat.py — aether_scalar_step, ConnectomeGraph
- scripts/run_stage.py
- tests/test_emulation_and_connectome.py — test_mode_a_open_loop_targets_finite_and_accurate, test_mode_b_pause_zero_drift_and_autonomous_repair, test_connectome_importers_and_human_nonclaim_guard
- README.md

Checkpoint candidates: none in the sampled extensions.

## NEUROWEAVE-N1

Inspected tree [1588d0ce0c91](https://github.com/kai9987kai/NEUROWEAVE-N1/tree/1588d0ce0c910932bf74d4190251ce9957ad2ae8). GitHub license field: MIT.

- src/neuroweave_n1/neuron.py — OperatingSpec, GraftInterface, NeuronSpec, quantize_value, NeuroweaveN1Neuron, SimpleMultiCompartmentNeuron, LIFReferenceNeuron, generate_test_waveforms
- src/neuroweave_n1/connectome.py — SignalPacket, MicroConnectome, estimate_routing_scaling
- src/neuroweave_n1/cli.py — main
- tests/test_neuroweave_n1.py — test_neuron_four_dendrites_six_soma_channels_and_baselines, test_compiler_explicitly_rejects_unsupported_mechanisms, test_compiler_produces_netlist_bom_and_estimates, test_circuit_waveform_fidelity_and_channel_independence, test_saturation_recovery_and_recurrent_stability, test_determinism_closed_loop_and_dale_law
- README.md

Checkpoint candidates: none in the sampled extensions.

## NEUROWEAVE-LAB

Inspected tree [65291a02245b](https://github.com/kai9987kai/NEUROWEAVE-LAB/tree/65291a02245bd5c1b411232645d20c12cdd6738b). GitHub license field: MIT.

- README.md
- index.html — is, rng32, mean, std, formatPct, toast, Readout, NeuroEngine

Checkpoint candidates: none in the sampled extensions.

## SONAPSE-FRACTAL

Inspected tree [34350b381367](https://github.com/kai9987kai/SONAPSE-FRACTAL/tree/34350b3813675bbe717de05ea559c489c7989436). GitHub license field: MIT.

- README.md
- sonapse_embodied_world_lab.html — rand, clamp, dist, normAngle, choose, log, settings, setStatus

Checkpoint candidates: none in the sampled extensions.

## CORTEX-ECCNR

Inspected tree [d7170adb2170](https://github.com/kai9987kai/CORTEX-ECCNR/tree/d7170adb2170b572d40168aa2b6a0f7fc0794b8e). GitHub license field: NOASSERTION.

- src/eccnr/connectome.py — _file_hashes, _verify_file, download_flywire, _map_super_class_to_role, prepare_flywire_cache, ConnectomeReference, load_flywire_subgraph, build_synthetic_connectome
- src/eccnr/env.py — govern_action, StepResult, ECCNRWorld
- src/eccnr/bptt.py — _TorchConnectomeActorCritic, _TorchANNActorCritic, train_bptt_steps, train_ann_bptt_steps, run_bptt_dtr, train_ewc_finetune_steps
- tests/test_eccnr.py — test_env_contract_and_state_cloning, test_cow_weights_dales_law_and_rollback, test_fusion_exact_inheritance_and_provenance, test_rewire_preserves_degrees, test_dtr_and_end_to_end_smoke, test_bptt_preserves_dales_law_and_topology, test_dendritic_delays_and_astrocyte_dynamics, test_qd_archive_ucb_and_gated_specialist_routing
- README.md

Checkpoint candidates: none in the sampled extensions.

## SUPERMIX-ANTIPODE

Inspected tree [6199ad9ff06b](https://github.com/kai9987kai/SUPERMIX-ANTIPODE/tree/6199ad9ff06b3a7591839365b9546403fa05a634). GitHub license field: NOASSERTION.

- src/supermix_antipode/memory/store.py — QuarantineViolationError, FailureMemoryRecord, ContrastiveTrainingPair, StructuredFailureMemoryStore, ExperienceBalancer
- src/supermix_antipode/core/checkpoint.py — SealedTestAccessError, SealedTestGuard, _FinalEvalCtx, set_deterministic_seed, state_dict_sha256, RollbackSnapshot, capture_rollback_snapshot, restore_rollback_snapshot
- src/supermix_antipode/memory/__init__.py
- tests/test_antipode_suite.py — test_tokenizer_zero_unk_and_span_alignment, test_sandbox_security_and_failure_taxonomy, test_split_leakage_hygiene_and_protein_accession_disjointness, test_sealed_test_guard_and_quarantine_invariants, test_mimomix_kv_cache_causality_lora_identity_and_determinism, test_prefix_masked_unlikelihood_zero_gradient_on_valid_prefix_and_stability, test_rollback_sparse_delta_journal_and_symbiosis_roundtrip, test_aether_non_differentiable_and_statistical_tests
- README.md

Checkpoint candidates: checkpoints/pilot/pilot_G1_pos_ordinary_s11.pt, checkpoints/pilot/pilot_G1_pos_ordinary_s29.pt, checkpoints/pilot/pilot_G2_pos_extra_data_s11.pt, checkpoints/pilot/pilot_G2_pos_extra_data_s29.pt, checkpoints/pilot/pilot_G3_corrected_sft_s11.pt, checkpoints/pilot/pilot_G3_corrected_sft_s29.pt, checkpoints/pilot/pilot_G4_random_neg_ctrl_s11.pt, checkpoints/pilot/pilot_G4_random_neg_ctrl_s29.pt.

## Supermix

Inspected tree [09fbca973d83](https://github.com/kai9987kai/Supermix/tree/09fbca973d83a404550fbb85d61ab7b5ad4fc061). GitHub license field: MIT.

- source/chat_memory.py — _vec_to_json, _vec_from_json, MemoryRow, ReflexionMemoryRow, ChatMemoryDB, render_memory_block, render_epistemic_constraint_block
- source/memory_authority.py — _norm, _policy_for_kind, _canonical_authority_payload, _content_digest, build_memory_authority, inspect_memory_authority, _inspection, authority_label
- source/run_v87_training.py — preflight, main
- test_memory_authority.py — _load, _row, test_source_and_runtime_memory_authority_are_exact_mirrors, test_direct_user_fact_is_attributed_but_never_evidence_or_control, test_non_user_origins_are_quarantined_and_have_no_capabilities, test_policy_or_content_tampering_fails_digest_validation, test_lifecycle_can_remove_recall_without_reissuing_the_content_digest, test_missing_or_inconsistent_lifecycle_metadata_fails_closed
- README.md

Checkpoint candidates: artifacts/autoresearch/continue_verify_20260320/adapter/adapter_model.safetensors, artifacts/autoresearch/distill_rank_iter_20260321/adapter/adapter_model.safetensors, artifacts/autoresearch/paper_iter_20260321/adapter/adapter_model.safetensors, artifacts/autoresearch/pref_len_ctrl_iter_20260321/adapter/adapter_model.safetensors, artifacts/autoresearch/pref_stop_iter_20260321/adapter/adapter_model.safetensors, artifacts/autoresearch/scoped_token_budget_iter_20260321/adapter/adapter_model.safetensors, artifacts/autoresearch/self_play_iter_20260321/adapter/adapter_model.safetensors, artifacts/autoresearch/token_budget_iter_20260321_c/adapter/adapter_model.safetensors.

## Supermix-Aether

Inspected tree [d0c8411ddcde](https://github.com/kai9987kai/Supermix-Aether/tree/d0c8411ddcdeced5fc5a60b3738ab36903d5ba7d). GitHub license field: MIT.

- aether/live/training.py — retention_eligible, _Cancelled, TrainingJob
- aether/neurofabric/plasticity.py — PlasticityReport, lesion_region_links, reconcile_model_topology, HebbianPlasticityEngine
- aether/cli.py — main
- tests/test_plasticity.py — small_model, test_lesion_region_links, test_hebbian_structural_plasticity, test_rejected_topology_preserves_the_entire_model, test_same_size_edge_reordering_keeps_weights_with_their_endpoints, test_membership_change_rebuilds_sensory_and_readout_buffers, test_complete_graph_rewiring_is_a_budget_preserving_noop, test_invalid_plasticity_settings_are_rejected
- README.md

Checkpoint candidates: reports/pilot-2026-11-07/checkpoints/attention-11.pt, reports/pilot-2026-11-07/checkpoints/attention-29.pt, reports/pilot-2026-11-07/checkpoints/attention-47.pt, reports/pilot-2026-11-07/checkpoints/modes-11.pt, reports/pilot-2026-11-07/checkpoints/modes-29.pt, reports/pilot-2026-11-07/checkpoints/modes-47.pt, reports/pilot-2026-11-07/checkpoints/phase-11.pt, reports/pilot-2026-11-07/checkpoints/phase-29.pt.

## Supermix-Poseidon

Inspected tree [b92654eec10e](https://github.com/kai9987kai/Supermix-Poseidon/tree/b92654eec10ed54598bc48e21394875e055aba38). GitHub license field: NOASSERTION.

- poseidon/memory.py — _tokens, _canonical, _json_copy, _carriers, MemoryBank
- poseidon/connectome.py — CircuitConfig, generate_authentic_connectome_topology, maslov_sneppen_edge_swap, generate_erdos_renyi_control, ConnectomeRecurrentCell, compare_circuit_topologies
- poseidon/neurograft.py — _vec_norm, _vec_dot, _softmax, _sigmoid, _kl_divergence, ConnectomeNode, ConnectomeEdge, ConnectomeSubgraph
- tests/test_memory.py — MemoryTests
- README.md

Checkpoint candidates: none in the sampled extensions.

## Graft-brain

Inspected tree [0c00b3c08f83](https://github.com/kai9987kai/Graft-brain/tree/0c00b3c08f8389a4073a28238c4beaf4bca39e3c). GitHub license field: MIT.

- graftbrain/graft.py — GraftedGraph, _pick, _wire, build
- graftbrain/connectomes.py — Connectome, make_proxy, _infer_roles, _subsample, _finish, load_flywire, load_neuprint, load_csv
- graftbrain/brain.py — GraftedBrain, NeuralInterface, Agent
- tests/test_tasks.py — steer, oracle
- README.md

Checkpoint candidates: state/graftbrain.pt.

## GhostInTheMachine

Inspected tree [b643efa5af4a](https://github.com/kai9987kai/GhostInTheMachine/tree/b643efa5af4ac490efc94a677b6ff665f52f543a). GitHub license field: MIT.

- tools/claims.py — resolve, _fmt, load, check_numbers, _text, render_table, render_md, _latest_meta
- src/ghost_v4/cli.py — _banner, cmd_demo, _phase_spec, cmd_calibrate, cmd_v3, cmd_campaign, cmd_lock, cmd_verify
- src/ghost_v5/cli.py — _banner, _status, _replication_spec, cmd_pilot, cmd_lock, cmd_verify, cmd_run, cmd_replicate
- tests/test_v5.py — test_v5_defaults_reproduce_v4_master_bit_for_bit, test_v5_defaults_reproduce_v4_twin_bit_for_bit, test_graded_authorship_controls_contingency, test_comparator_window_and_rerouting_change_only_what_they_claim, test_copula_normalize_is_rank_gaussian, test_ksg_matches_gaussian_ground_truth, test_ksg_sees_nonlinear_dependence_that_gaussian_misses, test_gc_and_ksg_psi_agree_on_sign_for_controls
- README.md

Checkpoint candidates: none in the sampled extensions.

## OMNIS-COGNITIVE

Inspected tree [65a333444287](https://github.com/kai9987kai/OMNIS-COGNITIVE/tree/65a3334442878633fb99472eb4cd3a2f696829ba). GitHub license field: MIT.

- mnemorph/memory.py — MemoryClass, compute_importance, cosine_similarity, MemoryRecord, MnemorphMemory
- sonapse/connectome.py — Neuron, Synapse, activate_neuron, SonapseConnectome
- frontier/memory_systems.py — ContinuumMemorySystem, BTSPBinaryMemory, ModernHopfieldAssociativeMemory, FastWeightsController, run_continuum_memory_benchmark, run_btsp_binary_memory_benchmark, run_associative_memory_benchmark, run_fast_weights_benchmark
- tests/__init__.py
- README.md

Checkpoint candidates: none in the sampled extensions.

## Evo-OMEGA

Inspected tree [c343e7be2eea](https://github.com/kai9987kai/Evo-OMEGA/tree/c343e7be2eeaff50e634966549d51cd34af3c54c). GitHub license field: MIT.

- cognition/neuron.py — LIFNeuronGroup
- cognition/connectome.py — Connectome
- cognition/plasticity.py — PlasticityEngine
- tests/test_engine.py — test_config_loads_and_hashes_deterministically, test_rng_streams_are_independent, test_time_manager_fixed_dt, test_spatial_hash_sorted_queries, test_initial_100_organisms_run_pause_resume_and_invariants
- README.md

Checkpoint candidates: none in the sampled extensions.

## Two-Soma-Neuron-Lab

Inspected tree [d622687507db](https://github.com/kai9987kai/Two-Soma-Neuron-Lab/tree/d622687507db657f75a82a5a652f4ca7e910b1cd). GitHub license field: GPL-3.0.

- README.md
- index.html — mulberry32, gaussian, sigmoid, sequence, reservoir, runState, linearSolve, fitRidge

Checkpoint candidates: none in the sampled extensions.
