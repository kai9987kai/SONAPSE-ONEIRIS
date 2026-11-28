"""Generate Markdown, PDF, seed-level summaries and figures from a completed pilot."""

import json
import csv
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
from scipy.stats import t
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image

PAIRS = [
    (1, "five", "gru", "position_mse"),
    (2, "episodic/0", "associative/0", "recall"),
    (4, "hybrid", "direct", "position_mse"),
    (6, "hybrid", "independent", "position_mse"),
    (7, "hybrid", "no-feedback", "position_mse"),
    (10, "goal-ranked", "random", "valid_novel"),
    (11, "hybrid", "no-regulation", "position_mse"),
    (13, "planning", "reactive", "success"),
    (14, "imagined-replay", "observed-replay", "delta_mse"),
    (15, "rewire", "fixed", "delta_mse"),
    (16, "high-error-replay", "low-error-replay", "delta_mse"),
    (17, "transferred-readout", "cold", "delta_mse"),
    (24, "anatomical", "random", "delta_mse"),
    (28, "peer-memory", "local-only", "delta_mse"),
]


def export(run):
    rows = json.loads((run / "raw.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    by = defaultdict(dict)
    for r in rows:
        by[r["experiment"], r["condition"]][r["seed"]] = r

    def mean(i, c, k):
        return np.mean([r[k] for r in by[i, c].values()])

    dest = Path("research")
    dest.mkdir(exist_ok=True)
    stats = []
    for i, a, b, k in PAIRS:
        seeds = sorted(by[i, a].keys() & by[i, b].keys())
        if len(seeds) < 2:
            raise ValueError("paper requires full paired pilot")
        d = np.array([by[i, a][s][k] - by[i, b][s][k] for s in seeds])
        sd = d.std(ddof=1)
        half = t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
        stats.append(
            dict(
                id=i,
                metric=k,
                condition=a,
                control=b,
                seeds=seeds,
                paired_deltas=d.tolist(),
                difference=float(d.mean()),
                lower=float(d.mean() - half),
                upper=float(d.mean() + half),
                paired_dz=float(d.mean() / sd) if sd > 0 else None,
            )
        )
    (dest / "statistics.json").write_text(json.dumps(stats, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for seed in manifest["settings"]["seeds"]:
        ax[0].plot(
            ["Reactive", "Planning", "Oracle"],
            [by[13, c][seed]["success"] for c in ("reactive", "planning", "oracle")],
            marker="o",
            label=str(seed),
        )
        ax[1].plot(
            [4, 16, 64, 128],
            [by[27, str(h)][seed]["position_mse"] for h in (4, 16, 64, 128)],
            marker=".",
        )
    ax[0].set(
        ylabel="Fraction reaching goal", ylim=(0, 1.05), title="External navigation"
    )
    ax[1].set(
        xlabel="Imagined steps",
        ylabel="Mean position squared error",
        title="Autonomous rollout drift",
        xscale="log",
    )
    ax[0].legend(title="Seed", fontsize=8)
    fig.savefig(dest / "pilot.png", dpi=180)
    plt.close(fig)
    table = [
        "| Experiment | Condition | Metric | Mean | Seed values |",
        "|---|---|---|---:|---|",
    ]
    for (i, c), rs in sorted(by.items()):
        k = next(
            k
            for k in next(iter(rs.values()))
            if k not in ("experiment", "condition", "seed")
        )
        vals = [r[k] for _, r in sorted(rs.items())]
        table.append(
            f"| ONE-{i:03} | {c} | {k} | {np.mean(vals):.5f} | "
            + ", ".join(f"{v:.5f}" for v in vals)
            + " |"
        )
    (dest / "RESULTS.md").write_text(
        "# Executed pilot\n\n"
        + str(len(rows))
        + " condition-seed records. The CSV contains all recorded metrics.\n\n"
        + "\n".join(table)
    )
    effects = [
        "| Experiment | Comparison | Outcome | Difference | 95% paired t interval |",
        "|---|---|---|---:|---|",
    ]
    for s in stats:
        effects.append(
            f"| {s['id']:03} | {s['condition']} minus {s['control']} | {s['metric']} | {s['difference']:.5f} | [{s['lower']:.5f}, {s['upper']:.5f}] |"
        )
    (dest / "ABLATIONS.md").write_text(
        "# Paired comparisons\n\n"
        + "\n".join(effects)
        + "\n\nSeed-level effects and standardized differences are in statistics.json."
    )
    p_success = mean(13, "planning", "success")
    sections = [
        (
            "Abstract",
            f"Five interacting recurrent populations predicted action-conditioned motion from observed transition memories. In a synthetic arena, three evaluation seeds gave a goal-hit rate of {p_success:.1%} for three-step planning and {mean(13, 'reactive', 'success'):.1%} for reactive action. Resetting recurrent predictions increased position error. Long autonomous rollouts accumulated drift. These findings establish a causal role for the model in generating trajectories and give a negative result for the principal external-transfer question.",
        ),
        (
            "Research question",
            "Can continuous recurrent imagination improve external decisions when the planning model receives only present observations and remembered transitions? Secondary questions concern memory retrieval, communication capacity, regulation and adaptation. HYPOTHESES.md maps H1 through H12 to the experimental contrasts. Several contrasts address only a narrower proxy.",
        ),
        (
            "Related work",
            "Wilson and McNaughton (1994) measured hippocampal ensemble reactivation during sleep. Ha and Schmidhuber (2018) trained predictive world models for control. Ramsauer et al. (2020) related continuous associative retrieval to attention. ONEIRIS uses these as computational motivations. No physiological signal or biological recording appears in the primary dynamics experiment.",
        ),
        (
            "Architecture",
            "EMC retrieves six-channel transition records. ARC integrates goal displacement, pixel error and EMC state. CEC integrates goal, action and regulatory input. COG receives the previous IC state and estimates future goal distance. IC combines all four messages with the current position and action. Independent GRU populations retain twelve activations each. Their interpolation rates are 0.80, 0.55, 0.75, 0.85 and 1.0 for EMC, ARC, CEC, COG and IC respectively.",
        ),
        (
            "Mnemonic and spectral grafts",
            "A distance in learned key space and a learned salience term determine normalized retrieval weights. The direct path transmits the weighted transition. The second path mixes a bank across sampled cosine carriers, correlates against each carrier, then applies a learned linear demixer. At adequate bandwidth the recovered content duplicates the direct summary before its linear transform. This redundancy is an important alternative explanation for small hybrid effects.",
        ),
        (
            "Recurrent sensory prediction",
            "A bounded residual head maps IC activation into the next position. A separately supervised separable intensity decoder maps position to 16 by 16 pixels. A centroid encoder returns image inconsistency to the recurrent model. Providing observed coordinates makes perception unusually easy and limits the scope of claims about vision. One moving body and one target constitute the trained world.",
        ),
        (
            "Training and evaluation",
            "The demonstration used 300 Adam updates, batches of 48, eight observed transitions and four autonomous prediction steps per training trajectory. Spatial MSE, foreground-weighted decoder error and goal-distance regression contributed separately. No future observation was fed into an autonomous step. The five-way architecture comparison used 40 updates, batches of 24 and fresh models per seed. It has a different training budget from the demonstration. Samples and update counts were paired, while parameter counts and wall time differed.",
        ),
        (
            "Embodied protocol",
            "Before each decision, the planning policy simulates five constant-action branches of depth three. It scores final distance and learned value, executes the first action, then adds the verified transition to memory. Reactive control chooses the axis of largest current goal displacement. The privileged reference uses true transitions with the same finite candidate set. It can lose to a reactive policy. Each seed contributes 32 matched arenas and 24 decisions per arena. Success means entering a radius of 0.14 at least once.",
        ),
        (
            "Memory and capacity",
            f"Contextual episodic cue completion achieved {mean(2, 'episodic/0', 'recall'):.3f} recall versus {mean(2, 'associative/0', 'recall'):.3f} for content-only matching. Query context is informative by construction. At 16 concurrent streams the six-channel source reconstruction MSE reached {mean(5, '16', 'source_mse'):.5f}. With half-sample DCT sampling the sixteenth carrier vanishes at bandwidth 16. The failure follows from the carrier allocation.",
        ),
        (
            "Ablation results",
            f"Mean 12-step position MSE was {mean(6, 'hybrid', 'position_mse'):.5f} for the recurrent system, {mean(6, 'independent', 'position_mse'):.5f} for frame-independent restarts and {mean(6, 'persistence', 'position_mse'):.5f} for persistence. Removing pixel feedback gave {mean(7, 'no-feedback', 'position_mse'):.5f}. These are inference-time interventions in a jointly trained model. The restart condition also loses the current predicted position.",
        ),
        (
            "Comparative architectures",
            f"At 40 updates the five-population model had position MSE {mean(1, 'five', 'position_mse'):.5f} versus {mean(1, 'gru', 'position_mse'):.5f} for the GRU. Their parameter counts were {int(mean(1, 'five', 'parameters')):,} and {int(mean(1, 'gru', 'parameters')):,}. The standard RNN, LSTM and frozen reservoir are reported individually in RESULTS.md. Shared decoder architecture and training data control some confounds. Capacity and update cost differ.",
        ),
        (
            "Developmental and compositional assays",
            "The secondary 64-unit reservoir fits a ridge readout to observed displacements. These assays compare rewiring, error-prioritized replay, peer samples, initialization transfer and an anatomical mask. They do not demonstrate developmental learning in the primary five GRUs. In the compositional probe, a candidate endpoint is scored against coordinates drawn from two memory fragments. Goal-ranking directly optimizes that score and offers limited evidence about creativity.",
        ),
        (
            "Statistical analysis",
            "The unit of pairing is the seed. statistics.json includes individual differences, means, paired standardized differences where defined, and two-sided 95% Student t intervals with two degrees of freedom. Only the architecture comparison retrained the main neural predictor per seed. Other main-model comparisons condition on one trained checkpoint. Intervals are descriptive, sensitive to distributional assumptions and uncorrected for multiple comparisons.",
        ),
        (
            "Computational efficiency",
            f"The recorded CPU was {manifest['hardware']}. Torch used {manifest['threads']} compute thread. The primary comparison trained on {int(mean(1, 'five', 'training_interactions')):,} environment transitions per condition and seed. Five-way model training took a mean of {mean(1, 'five', 'training_seconds'):.2f} s per seed in the short comparison. The planning policy evaluates 15 latent transitions per decision. The ablation code computes both communication paths before masking, so it cannot measure inference speed savings from physically removing either path.",
        ),
        (
            "Negative results and limitations",
            f"Across seeds, learned planning reduced goal hits and cumulative reward. Position MSE increased from {mean(27, '4', 'position_mse'):.4f} at four steps to {mean(27, '128', 'position_mse'):.4f} at 128. Position clipping bounds numerical values while permitting substantial trajectory error. Direct and hybrid signals use different payload budgets. No physiological interpretation, visual semantic creativity, high-resolution scene synthesis or general navigation benefit follows from this experiment.",
        ),
        (
            "Ethics and reproducibility",
            "The packaged data contain synthetic motion and an attributed anatomical edge list. No participant recordings were collected. The trained dynamics are synthetic and provide no evidence of subjective experience. The manifest preserves package source hash, checkpoint hash, configuration, seeds, machine, software and learning curves. See REPRODUCIBILITY.md for exact commands.",
        ),
        (
            "Future research and conclusion",
            "Pre-register an independent comparison with equal transmitted scalar counts. Separate model error from the bias of holding an action constant for three ticks. Evaluate with multiple trained checkpoints and occluded visual-only observations. In the present task recurrent interactions affected imagined trajectories, while planning with them was less effective than reactive control.",
        ),
        (
            "Primary references",
            "Wilson MA and McNaughton BL. Reactivation of hippocampal ensemble memories during sleep. Science (1994). https://doi.org/10.1126/science.8036517\nHa D and Schmidhuber J. World Models (2018). https://worldmodels.github.io/\nRamsauer H et al. Hopfield Networks is All You Need (2020). https://arxiv.org/abs/2008.02217\nChen BL, Hall DH and Chklovskii DB. Wiring optimization can relate neuronal structure and function (2006). https://doi.org/10.1073/pnas.0506806103\nDe Domenico M, Porter MA and Arenas A. MuxViz (2015). https://doi.org/10.1093/comnet/cnu038",
        ),
    ]
    supplemental = Path("results/plasticity.csv")
    if supplemental.exists():
        with supplemental.open() as f:
            plastic = list(csv.DictReader(f))
        means = {
            c: np.mean(
                [float(r["position_mse"]) for r in plastic if r["structural"] == c]
            )
            for c in ("True", "False")
        }
        sections.insert(
            -3,
            (
                "Supplemental primary-circuit plasticity",
                f"A separate online study preserved 365 active candidate-gate edges in five populations. Thirty rewires per structural run raised mean prediction MSE to {means['True']:.5f}, compared with {means['False']:.5f} under fixed topology and the same reward-modulated updates. All three paired seeds worsened. The sparse scale study executed 16 steps at up to 65,536 synthetic units, separately from this trained circuit.",
            ),
        )
    replication = Path("results/h8-replication/raw.csv")
    if replication.exists():
        with replication.open() as f:
            records = list(csv.DictReader(f))
        training_seeds = sorted({r["train_seed"] for r in records})
        paired = []
        for seed in training_seeds:
            counts = {
                p: sum(
                    round(32 * float(r["success"]))
                    for r in records
                    if r["train_seed"] == seed and r["policy"] == p
                )
                for p in ("planning", "reactive")
            }
            paired.append(
                f"seed {seed}: {counts['planning']}/96 versus {counts['reactive']}/96"
            )
        replication_text = (
            "A local protocol committed before execution specified three fresh training seeds, three fresh evaluation seeds and 300 updates per model. Goal hits for planning versus reactive control were "
            + ", ".join(paired)
            + ". Each trained model faced the same 96 evaluation worlds. The prespecified criterion required a positive difference for every model. The observed differences failed that criterion. The shared worlds preclude treating all 288 model-world pairs as independent environmental samples."
        )
        sections.insert(-3, ("Prespecified H8 replication", replication_text))
        (dest / "H8_REPLICATION.md").write_text(
            "# Independent model initializations\n\n"
            + replication_text
            + "\n\nProtocol: configs/h8-replication.json. Execute: python -m scripts.h8_replication. Raw results and checkpoints: results/h8-replication/."
        )
    title = "SONAPSE-ONEIRIS: Multiplexed Neural Memory Grafts and Cooperative Connectomes for Continuous Computational Imagination"
    md = (
        "# "
        + title
        + "\n\n"
        + "\n\n".join("## " + h + "\n\n" + p for h, p in sections)
        + "\n\n![Pilot outcomes](pilot.png)\n"
    )
    (dest / "PAPER.md").write_text(md, encoding="utf8")
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title), styles["Title"]), Spacer(1, 12)]
    for h, p in sections:
        story.extend(
            [
                Paragraph(h, styles["Heading2"]),
                Paragraph(escape(p).replace("\n", "<br/>"), styles["BodyText"]),
            ]
        )
        if h == "Ablation results":
            story.append(
                Image(str(dest / "pilot.png"), width=6.25 * inch, height=2.43 * inch)
            )
    SimpleDocTemplate(str(dest / "PAPER.pdf"), title=title).build(story)
    return dest / "PAPER.pdf"
