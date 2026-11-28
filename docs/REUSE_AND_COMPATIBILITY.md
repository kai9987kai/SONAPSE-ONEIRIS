# Reuse and compatibility

SCX is the directly reused upstream implementation. vendor contains its pure-Python wheel and original MIT license. Its official load, save, validation, typed region, point-neuron and connection APIs were exercised against a trained model and a resumed optimizer. The ONEIRIS extension is versioned separately. A generic SCX structure lacks the ONEIRIS tensors needed to run the trained dynamics. The simulator explicitly rejects that case.

SPECTRA encodes protocol choices and provenance in SignalPacket and adapter registries. ONEIRIS sends differentiable batched tensors during training and typed scalar/vector envelopes in its instrumentation. Those schemas are different. Direct tensor compatibility or SPECTRA interoperability was not tested. SYMBIOSIS uses immutable checkpoints and sparse deltas. ONEIRIS uses the SCX reference writer and stores optimizer tensors explicitly.

In the sampled Sonapse-LAB and MORPHOGENESIS sources the graft builder creates mapped graph structures. MORPHOGENESIS also has an ExpandedPhysiologyState and an affect investigation loop. NEUROWEAVE-N1 exposes multicompartment and LIF reference classes. Their state representations differ from five learned GRU populations with six-channel indexed memories. The neuron and regulation assays here are independent implementations. No upstream neuronal behavior is inferred from the common names.

NEURO-VIRTUAL and CORTEX-ECCNR expose sparse/anatomical graph import and synthetic controls. ONEIRIS uses a small induced electrical subgraph and random connectivity of matching undirected edge count. Data attribution, node labels and license files accompany the edge list. The original source revision is in datasets/celegans/REVISION. The external sources were not modified.

ANTIPODE distinguishes failure records and quarantined stores. ONEIRIS compares verified residual ranks and keeps training, exploratory evaluation and pilot data streams separate. The Supermix, Aether and Poseidon checkpoint and memory interfaces are candidates for future adapters. Their weights were not loaded. NEUROWEAVE-LAB, FRACTAL and Two-Soma expose browser-side engines or readout routines. They provided interface comparisons only. The pinned source inventory records the additional repositories and file paths.


The reference reader also loaded and validated the upstream examples/generated/trained.scx fixture (75 neurons and 538 connections). It contains SCX state for its upstream model. The ONEIRIS model loader requires its own v1 extension.
