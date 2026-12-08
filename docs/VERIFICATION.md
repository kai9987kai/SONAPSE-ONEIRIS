# Release verification

## Live policy arena

The starting checkout passed all 67 tests. The expanded suite passed all 75, including the live Chromium and standalone-file workflows. Tests cover matched solo and paired trajectories, isolated studio state, the 96-tick boundary, frozen forecasts against independently stepped trajectories, and replay followed by continuation in every arena mode. The browser test also checks stale tick rejection, run-file export/import and the 390-pixel mobile layout.

The bundled checkpoint produced [these per-world forecast measurements](../results/arena-calibration.json) across 480 observed validation ticks. The [arena screenshot](policy-arena.png) shows an actual paired run at tick 18, with seed 159 and planning depth four.

## Original release

The local build passed 67 automated tests with zero failures and zero skips. Ruff passed across scripts, tests and the research package. The live HTTP observatory, its single-step and memory-edit controls, session restoration, and the offline file replay were exercised in Chromium. A separate browser check consolidated five imagined futures, inspected the prospective tier and ranked counterfactual actions. The observed live studio is shown in observatory.png.

The editable package installed successfully in the available Windows ARM64 Python environment. The SCX training test matched every parameter and the recorded loss curve after interruption and restoration. The PDF was opened and its pages yielded text. The host CPU executed all reported studies. Physical sensor access and accelerator execution remain unverified.

The 28-ID pilot produced 303 condition-seed records. A second full execution from local Git revision 00e2291 matched all original scientific measurements exactly. Timing and process memory are machine-dependent. The separate H8 study trained three new checkpoints and compared them on previously unused evaluation seeds. See research/H8_REPLICATION.md, results/reproduction and results/h8-replication.

The complete specification is partially implemented. MASTER_PROMPT_AUDIT.md maps its sections to code, tests, results and outstanding requirements. The 65,536-unit scale measurement applies to the sparse substrate. The trained visual demonstration runs at a native resolution of 16 by 16.
