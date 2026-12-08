"""Generate the README figures (light + dark variants).

    python scripts/make_figures.py

Outputs (written to ./figures):
    multitask-model-{light,dark}.svg  - the questionnaire-anchored multitask model (report Figure 2)
    gate4-{light,dark}.svg            - Gate 4 external test (report Figure 6)
    country-shortcut-{light,dark}.svg - cough AUROC pooled vs inside countries (report Figure 3a, Table 6)
    architecture-{light,dark}.svg     - midterm: preprocessing pipeline and the VGGish + TB-head network
    baseline-auroc-{light,dark}.svg   - midterm: our baselines against Zhang et al. (2026)
    probe-{light,dark}.svg            - midterm: what a linear probe recovers from the cough features (Zambia)
    gain-forest-{light,dark}.svg      - Phase I: gain from adding the cough, every dataset and setting
    context-vs-tb-{light,dark}.svg    - Phase I: recording context versus TB status, all three datasets

Every number below is copied from the printed outputs of the notebooks in notebooks/ or, where a
notebook is not in the repository yet, from the final report (docs/final_report.pdf).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.path.join(ROOT, "figures")

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "panel": "#f4f3ef",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "s1": "#2a78d6",
        "s1_soft": "#cde2fb",
        "s2": "#eb6834",
        "s2_soft": "#fbe0d4",
        "s3": "#1baf7a",
        "neutral": "#d5d4ce",
    },
    "dark": {
        "surface": "#1a1a19",
        "panel": "#232322",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "s1": "#3987e5",
        "s1_soft": "#16375e",
        "s2": "#d95926",
        "s2_soft": "#4a2614",
        "s3": "#199e70",
        "neutral": "#4a4a47",
    },
}

FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", monospace'


# --------------------------------------------------------------------------- #
# Architecture diagram
# --------------------------------------------------------------------------- #
def architecture_svg(t):
    W, H = 960, 624
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family=\'{FONT}\' role="img" aria-labelledby="title desc">',
        '<title id="title">Cough-audio pipeline and VGGish architecture</title>',
        '<desc id="desc">Session recordings from four simultaneous devices are relabelled and audited, '
        "cut into single coughs with a CLAP-based extractor, converted to 64 by 97 log-mel spectrograms, "
        "balanced and augmented for training only, and resized to 96 by 64. VGGish applies six 3 by 3 "
        "convolutions with 64, 128, 256, 256, 512 and 512 channels and four max-pooling layers, then fully "
        "connected layers of 4096, 4096 and 128 units. A head of 128 to 16 to 1 units outputs a TB logit. "
        "A participant's score is the median clip probability over all clips and four inner-fold models.</desc>",
        f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["muted"]}"/></marker></defs>',
        f'<rect width="{W}" height="{H}" rx="16" fill="{t["surface"]}"/>',
    ]

    def text(x, y, s, size=13, fill=None, weight=400, anchor="middle", family=None):
        fam = f" font-family='{family}'" if family else ""
        out.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill or t["ink"]}" text-anchor="{anchor}"{fam}>{s}</text>'
        )

    def arrow(x1, y1, x2, y2):
        out.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{t["muted"]}" stroke-width="1.5" marker-end="url(#arrow)"/>'
        )

    # ---- Part 1: data pipeline -------------------------------------------- #
    text(40, 44, "1 · DATA PIPELINE", 12, t["muted"], 700, "start")
    stages = [
        ("Session .wav", "4 devices", "recorded simultaneously", None),
        ("Relabel + audit", "62 fixes", "cross-correlation check", None),
        ("Cough extractor", "clips &lt; 1 s", "CLAP, same cuts per device", None),
        ("Log-mel", "64 × 97", "25 ms win · 10 ms hop", None),
        ("Balance + augment", "phone×site×TB", "train only", "dash"),
        ("Resize", "96 × 64", "VGGish input", None),
    ]
    bw, bh, gap, x0, y0 = 134, 84, 20, 40, 62
    for i, (title, big, sub, style) in enumerate(stages):
        x = x0 + i * (bw + gap)
        dash = ' stroke-dasharray="5 4"' if style == "dash" else ""
        stroke = t["s2"] if style == "dash" else t["axis"]
        fill = t["s2_soft"] if style == "dash" else t["panel"]
        out.append(
            f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="10" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.5"{dash}/>'
        )
        text(x + bw / 2, y0 + 24, title, 12.5, t["ink"], 600)
        text(x + bw / 2, y0 + 49, big, 13.5 if len(big) < 12 else 12, t["ink"], 700, family=MONO)
        text(x + bw / 2, y0 + 70, sub, 10.5, t["ink2"])
        if i < len(stages) - 1:
            arrow(x + bw + 2, y0 + bh / 2, x + bw + gap - 3, y0 + bh / 2)

    # elbow connector from Resize into the network panel
    py = 214
    fx = x0 + 5 * (bw + gap) + bw / 2
    out.append(
        f'<path d="M{fx},{y0 + bh + 4} L{fx},{y0 + bh + 24} L72,{y0 + bh + 24} L72,{py - 4}" '
        f'fill="none" stroke="{t["muted"]}" stroke-width="1.5" marker-end="url(#arrow)"/>'
    )

    # ---- Part 2: network -------------------------------------------------- #
    out.append(
        f'<rect x="24" y="{py}" width="{W - 48}" height="{H - py - 24}" rx="14" '
        f'fill="none" stroke="{t["grid"]}" stroke-width="1.5"/>'
    )
    text(40, py + 30, "2 · VGGISH (AudioSet-pretrained, fine-tuned end to end) + TB HEAD  ·  72.14 M parameters",
         12, t["muted"], 700, "start")

    # (kind, box width, box height, label above, label below)
    # conv stages: width grows with channels, height shrinks with the spatial size (time frames)
    items = [
        ("in", 12, 176, "1", "96×64"),
        ("conv", 22, 176, "64", "96×64"),
        ("conv", 30, 112, "128", "48×32"),
        ("conv", 42, 72, "256 ×2", "24×16"),
        ("conv", 56, 46, "512 ×2", "12×8"),
        ("flat", 12, 176, "12 288", "flatten"),
        ("fc", 22, 150, "4 096", "FC1"),
        ("fc", 22, 150, "4 096", "FC2"),
        ("emb", 22, 44, "128", "embed"),
        ("head", 22, 24, "16", "FC"),
        ("head", 22, 12, "1", "logit"),
    ]
    cy = py + 170
    left, right = 70, W - 70
    total_w = sum(w for _, w, *_ in items)
    step_gap = (right - left - total_w) / (len(items) - 1)
    x = left
    prev = None
    for kind, w, h, above, below in items:
        y = cy - h / 2
        if kind == "in" or kind == "flat":
            fill, stroke = t["neutral"], t["axis"]
        elif kind == "head":
            fill, stroke = t["s2"], t["s2"]
        elif kind == "emb":
            fill, stroke = t["s3"], t["s3"]
        else:
            fill, stroke = t["s1"], t["s1"]
        if kind == "conv":
            # a stacked look for the feature-map volume
            out.append(
                f'<rect x="{x + 5:.1f}" y="{y - 5:.1f}" width="{w}" height="{h}" rx="4" '
                f'fill="{t["s1_soft"]}" stroke="{stroke}" stroke-width="1"/>'
            )
        out.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="4" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        )
        text(x + w / 2, cy - 100, above, 12, t["ink"], 700, family=MONO)
        text(x + w / 2, cy + 108, below, 11, t["ink2"], 600, family=MONO if "×" in below else None)
        if prev is not None:
            arrow(prev + 4, cy, x - 4, cy)
        prev = x + w + (5 if kind == "conv" else 0)
        x += w + step_gap

    # bracket labels for the two halves of the backbone
    def bracket(x1, x2, label):
        yb = cy + 126
        out.append(
            f'<path d="M{x1:.1f},{yb - 6} L{x1:.1f},{yb} L{x2:.1f},{yb} L{x2:.1f},{yb - 6}" '
            f'fill="none" stroke="{t["axis"]}" stroke-width="1.2"/>'
        )
        text((x1 + x2) / 2, yb + 18, label, 11.5, t["ink2"], 600)

    xs = [left]
    for _, w, *_ in items:
        xs.append(xs[-1] + w + step_gap)
    bracket(xs[1] - 4, xs[5] - step_gap + 4, "convolutional features · 4.50 M params")
    bracket(xs[6] - 4, xs[9] - step_gap + 4, "embedding MLP · 67.64 M")
    bracket(xs[9] - 4, xs[11] - step_gap + 4, "head · 2 081")

    # legend
    ly = H - 58
    chips = [
        (t["s1"], "Conv 3×3 + ReLU, then MaxPool 2×2"),
        (t["s3"], "128-d embedding"),
        (t["s2"], "Linear 128→16 · ReLU · Dropout 0.5 · Linear 16→1"),
    ]
    cx = 48
    for color, label in chips:
        out.append(f'<rect x="{cx}" y="{ly - 10}" width="14" height="14" rx="3" fill="{color}"/>')
        text(cx + 20, ly + 2, label, 11.5, t["ink2"], 600, "start")
        cx += 34 + 6.3 * len(label)
    text(48, ly + 26,
         "Participant score = median of sigmoid(logit) over all of the participant's clips and the 4 inner-fold models.",
         11.5, t["ink2"], 400, "start")

    out.append("</svg>")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _style(ax, fig, t):
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    ax.grid(axis="y", color=t["grid"], lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(colors=t["ink2"], length=0, labelsize=10)


def _rc():
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "none", "svg.hashsalt": "coughtb"})


def baseline_svg(t, path):
    """Our AUROC (mean ± s.d. over test folds) against the values published by Zhang et al."""
    _rc()
    groups = ["Questionnaire\n(all 1,823)", "Questionnaire\n(audio cohort, 325)", "Cough · VGGish\n(audio cohort, 325)"]
    ours = [(0.759, 0.029), (0.749, 0.094), (0.740, 0.086)]
    published = [(0.767, 0.025), None, (0.755, 0.056)]

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=100)
    _style(ax, fig, t)
    w = 0.34
    for i, (o, p) in enumerate(zip(ours, published)):
        ax.bar(i - w / 2, o[0], w, yerr=o[1], color=t["s1"], ecolor=t["ink2"], capsize=4,
               label="ours" if i == 0 else None)
        ax.text(i - w / 2, 0.42, f"{o[0]:.3f}", ha="center", va="bottom", rotation=90,
                color="#ffffff", fontsize=10, fontweight="bold")
        if p:
            ax.bar(i + w / 2, p[0], w, yerr=p[1], color=t["neutral"], ecolor=t["ink2"], capsize=4,
                   label="Zhang et al. (2026)" if i == 0 else None)
            ax.text(i + w / 2, 0.42, f"{p[0]:.3f}", ha="center", va="bottom", rotation=90,
                    color=t["ink"], fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("AUROC (mean ± s.d. over test folds)", color=t["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=10.5, ncol=2)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    ax.set_title("Baselines on Zambia CIDRZ against the published values", loc="left",
                 color=t["ink"], fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=t["surface"])
    plt.close(fig)


def probe_svg(t, path):
    """Linear-probe AUROC on unseen participants: phone identity versus TB status."""
    _rc()
    feats = ["Spectrogram summary\n(mean + s.d. per mel band)", "VGGish embedding\n(pretrained, frozen)"]
    phone = [0.994, 0.912]
    tb_person = [0.665, 0.651]

    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=100)
    _style(ax, fig, t)
    w = 0.34
    for i in range(2):
        ax.bar(i - w / 2, phone[i], w, color=t["s1"], label="recover the phone" if i == 0 else None)
        ax.bar(i + w / 2, tb_person[i], w, color=t["s2"], label="recover TB status (per person)" if i == 0 else None)
        ax.text(i - w / 2, phone[i] + 0.01, f"{phone[i]:.3f}", ha="center", va="bottom", color=t["ink"],
                fontsize=10.5, fontweight="bold")
        ax.text(i + w / 2, tb_person[i] + 0.01, f"{tb_person[i]:.3f}", ha="center", va="bottom",
                color=t["ink"], fontsize=10.5, fontweight="bold")
    ax.axhline(0.5, color=t["muted"], lw=1.2, ls="--")
    ax.text(1.62, 0.505, "chance", color=t["muted"], fontsize=10, ha="right", va="bottom")
    ax.set_xticks(range(2), feats)
    ax.set_xlim(-0.6, 1.65)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("AUROC on unseen participants", color=t["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    ax.set_title("The features encode the phone far better than TB", loc="left",
                 color=t["ink"], fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=t["surface"])
    plt.close(fig)


def gain_forest_svg(t, path):
    """Gain from adding the cough (AUROC(A) - AUROC(B), DeLong 95 % CI) in every setting run so far.

    Zambia and Kenya rows: notebooks/phase1_diagnosis/03 Step 10 (pretrained VGGish + linear probe).
    CODA rows: notebooks/phase1_diagnosis/04 Steps 7-8 (pretrained VGGish).
    """
    _rc()
    rows = [  # (label, delta, lo, hi, kind)
        ("Zambia, within country", 0.019, -0.01, 0.04, "within"),
        ("Kenya, within country", -0.006, -0.04, 0.03, "within"),
        ("CODA, random split (7 countries mixed)", 0.014, 0.00, 0.02, "within"),
        ("Zambia → Kenya", -0.016, -0.05, 0.01, "new"),
        ("Kenya → Zambia", -0.003, -0.02, 0.02, "new"),
        ("CODA, leave-one-country-out (pooled)", 0.008, -0.00, 0.02, "new"),
        ("CODA, held-out Madagascar", -0.076, -0.12, -0.04, "new"),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=100)
    _style(ax, fig, t)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=t["grid"], lw=1)
    n = len(rows)
    for i, (label, d, lo, hi, kind) in enumerate(rows):
        y = n - 1 - i
        color = t["s1"] if kind == "within" else t["s2"]
        ax.plot([lo, hi], [y, y], color=color, lw=2.4, solid_capstyle="round")
        ax.plot(d, y, "o", ms=8, color=color, mec=t["surface"], mew=2, zorder=5)
        ax.text(0.105, y, f"{d:+.3f}", va="center", ha="right", color=t["ink"], fontsize=10.5,
                fontweight="bold", family="monospace")
    ax.axvline(0, color=t["muted"], lw=1.2, ls="--")
    ax.set_yticks(range(n), [r[0] for r in rows][::-1])
    ax.set_xlim(-0.14, 0.11)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Gain Δ = AUROC(questions + cough) − AUROC(questions)", color=t["ink2"], fontsize=10.5)
    ax.plot([], [], "o-", color=t["s1"], label="same population")
    ax.plot([], [], "o-", color=t["s2"], label="new country")
    leg = ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    ax.set_title("Adding the cough to the questionnaire: gain with 95 % DeLong CI", loc="left",
                 color=t["ink"], fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=t["surface"])
    plt.close(fig)


def context_svg(t, path):
    """Recording context versus TB status from the same pretrained-VGGish features (linear probes,
    unseen participants). Sources: notebooks/phase1_diagnosis/ 02 Section 3, 03 Steps 8 and 10, 04 Step 9."""
    _rc()
    groups = ["Zambia\nphone (3 models)", "Kenya\ndevice (phone + 2 mics)", "CODA\ncountry (7, same app)",
              "Zambia vs Kenya\ncountry"]
    context = [0.912, 0.666, 0.900, 0.986]
    tb = [0.651, 0.712, 0.675, None]

    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=100)
    _style(ax, fig, t)
    w = 0.34
    for i in range(len(groups)):
        ax.bar(i - w / 2, context[i], w, color=t["s1"], label="recover the recording context" if i == 0 else None)
        ax.text(i - w / 2, context[i] + 0.01, f"{context[i]:.3f}", ha="center", va="bottom", color=t["ink"],
                fontsize=10.5, fontweight="bold")
        if tb[i] is not None:
            ax.bar(i + w / 2, tb[i], w, color=t["s2"], label="recover TB status (per person)" if i == 0 else None)
            ax.text(i + w / 2, tb[i] + 0.01, f"{tb[i]:.3f}", ha="center", va="bottom", color=t["ink"],
                    fontsize=10.5, fontweight="bold")
    ax.axhline(0.5, color=t["muted"], lw=1.2, ls="--")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0.4, 1.08)
    ax.set_ylabel("AUROC on unseen participants", color=t["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=2)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    ax.set_title("A cough reveals where it was recorded more easily than TB", loc="left",
                 color=t["ink"], fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=t["surface"])
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Phase II: the multitask model, Gate 4 and the country shortcut
# --------------------------------------------------------------------------- #
def multitask_svg(t):
    """The multitask model for one participant (report Figure 2, notebooks/phase2_multitask/11)."""
    W, H = 1000, 600
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family=\'{FONT}\' role="img" aria-labelledby="title desc">',
        '<title id="title">The questionnaire-anchored multitask model</title>',
        '<desc id="desc">Each cough is encoded by frozen HeAR into 512 numbers, projected to 64, and a '
        "participant's coughs are pooled with attention into a 64-number summary. The questionnaire is "
        "imputed, standardised and mapped to 32 numbers. A fusion head on the 96 joined numbers outputs the "
        "probability of TB, which is referred if it exceeds a threshold set for 90 percent sensitivity. "
        "During training only, an audio head and a questionnaire head add auxiliary losses with weight 0.3, "
        "each cough is drawn from its clean or augmented embeddings, and people are reweighted so every "
        "country has a 50 percent TB rate. 39,524 trained parameters; HeAR is frozen.</desc>",
        f'<defs><marker id="mt-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["muted"]}"/></marker></defs>',
        f'<rect width="{W}" height="{H}" rx="16" fill="{t["surface"]}"/>',
    ]

    def text(x, y, s, size=12.5, fill=None, weight=400, anchor="middle", family=None):
        fam = f" font-family='{family}'" if family else ""
        out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill or t["ink"]}" text-anchor="{anchor}"{fam}>{s}</text>')

    def box(x, y, w, h, title, big, sub, kind="panel"):
        fill, stroke, dash = t["panel"], t["axis"], ""
        if kind == "frozen":
            fill, stroke, dash = t["neutral"], t["muted"], ""
        elif kind == "branch":
            fill, stroke = t["s1_soft"], t["s1"]
        elif kind == "fusion":
            fill, stroke = t["s2_soft"], t["s2"]
        elif kind == "aux":
            fill, stroke, dash = t["surface"], t["muted"], ' stroke-dasharray="5 4"'
        elif kind == "out":
            fill, stroke = t["s3"], t["s3"]
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="1.5"{dash}/>')
        ink = "#ffffff" if kind == "out" else t["ink"]
        text(x + w / 2, y + 22, title, 12.5, ink, 600)
        if big:
            text(x + w / 2, y + 44, big, 12.5, ink, 700, family=MONO)
        if sub:
            text(x + w / 2, y + 63, sub, 10.5, "#ffffff" if kind == "out" else t["ink2"])

    def arrow(x1, y1, x2, y2):
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{t["muted"]}" '
                   f'stroke-width="1.5" marker-end="url(#mt-arrow)"/>')

    def elbow(x1, y1, x2, y2):
        mx = (x1 + x2) / 2
        out.append(f'<path d="M{x1:.1f},{y1:.1f} L{mx:.1f},{y1:.1f} L{mx:.1f},{y2:.1f} L{x2:.1f},{y2:.1f}" '
                   f'fill="none" stroke="{t["muted"]}" stroke-width="1.5" marker-end="url(#mt-arrow)"/>')

    bw, bh = 128, 76
    xs = [28, 180, 332, 484, 636]
    yc, yq, yf = 92, 300, 196

    text(28, 44, "(a) COUGH BRANCH · one summary per person", 12, t["muted"], 700, "start")
    box(xs[0], yc, bw, bh, "Cough audio", "m × 0.5 s", "repeated to 2 s")
    box(xs[1], yc, bw, bh, "HeAR (frozen)", "m × 512", "ViT-L, ~300 M params", "frozen")
    box(xs[2], yc, bw, bh, "Projection", "512 → 64", "LayerNorm · Linear · GELU", "branch")
    box(xs[3], yc, bw, bh, "Attention", "64 → 32 → 1", "tanh · softmax over coughs", "branch")
    box(xs[4], yc, bw, bh, "Pool Σ αᵢⱼ zᵢⱼ", "hᵢ ∈ ℝ⁶⁴", "person summary", "branch")
    for a, b in zip(xs, xs[1:]):
        arrow(a + bw + 2, yc + bh / 2, b - 3, yc + bh / 2)

    text(28, yq - 14, "(b) QUESTIONNAIRE BRANCH", 12, t["muted"], 700, "start")
    box(xs[0], yq, bw, bh, "Questionnaire", "9 or 13 items", "age, sex, HIV, cough…")
    box(xs[1], yq, bw, bh, "Impute + scale", "median · z", "training statistics only")
    box(xs[2], yq, bw, bh, "Linear + GELU", "9 → 32", "dropout 0.2", "branch")
    box(xs[4], yq, bw, bh, "Questionnaire", "gᵢ ∈ ℝ³²", "summary", "branch")
    arrow(xs[0] + bw + 2, yq + bh / 2, xs[1] - 3, yq + bh / 2)
    arrow(xs[1] + bw + 2, yq + bh / 2, xs[2] - 3, yq + bh / 2)
    arrow(xs[2] + bw + 2, yq + bh / 2, xs[4] - 3, yq + bh / 2)

    fx, fw = 806, 150
    text(fx, 44, "(c) FUSION AND DECISION", 12, t["muted"], 700, "start")
    box(fx, yf, fw, bh, "Fusion head", "96 → 32 → 1", "on [hᵢ ; gᵢ], GELU", "fusion")
    box(fx, yf + 118, fw, 74, "P(TB) = ŷᶠ", "refer if ≥ τ", "τ set for 90 % sensitivity", "out")
    arrow(fx + fw / 2, yf + bh + 2, fx + fw / 2, yf + 115)
    box(fx, yc - 4, fw, 62, "Audio head", "64 → 1", "", "aux")
    box(fx, yq + 96, fw, 62, "Question head", "32 → 1", "", "aux")
    text(fx + fw / 2, yc + 52, "training only", 10.5, t["muted"])
    text(fx + fw / 2, yq + 96 + 56, "training only", 10.5, t["muted"])

    hx, hy, gy = xs[4] + bw, yc + bh / 2, yq + bh / 2
    elbow(hx + 2, hy, fx - 3, yf + 26)
    elbow(hx + 2, gy, fx - 3, yf + 50)
    arrow(hx + 2, hy - 14, fx - 3, yc + 20)
    elbow(hx + 2, gy + 14, fx - 3, yq + 96 + 31)

    ty = 478
    out.append(f'<rect x="28" y="{ty}" width="{W - 56}" height="104" rx="12" fill="{t["s2_soft"]}" '
               f'stroke="{t["s2"]}" stroke-width="1.5" stroke-dasharray="5 4"/>')
    text(46, ty + 26, "Training only", 12.5, t["ink"], 700, "start")
    lines = [
        "Augmented copies: each epoch, every cough is drawn from its clean HeAR vector or one of four augmented copies (Stage 2 bank).",
        "Rebalancing: person weights wᵢ = n꜀ / (2 n꜀,ᵧ), so every training country has a 50 % TB rate and recognising a country earns nothing.",
        "Loss: L = ℓ(ŷᶠ, y) + 0.3 · [ ℓ(ŷᵃ, y) + ℓ(ŷ𝑞, y) ]  (Gradient Blending). AdamW 1e-3, 3 seeds averaged. 39,524 trained parameters; HeAR frozen.",
    ]
    for k, s in enumerate(lines):
        text(46, ty + 50 + 20 * k, s, 11.5, t["ink2"], 400, "start")

    out.append("</svg>")
    return "\n".join(out)


def gate4_svg(t, path):
    """Gate 4 (report Figure 6), numbers from notebooks/phase2_multitask/12 Section 11."""
    _rc()
    sets = ["Zambia\n(all phones)", "Phone A", "Phone B", "Phone C", "Kenya\n(case-control)"]
    models = [  # name, colour key, AUROCs per dataset
        ("questionnaire", "neutral", [0.696, 0.693, 0.703, 0.696, 0.668]),
        ("frozen HeAR", "s1", [0.715, 0.712, 0.694, 0.691, 0.599]),
        ("rebalanced cough branch", "s3", [0.741, 0.731, 0.728, 0.746, 0.585]),
        ("multitask", "s2", [0.749, 0.742, 0.750, 0.759, 0.681]),
    ]
    gains = [(0.053, 0.020, 0.086), (0.049, 0.018, 0.082), (0.047, 0.014, 0.080), (0.063, 0.028, 0.099),
             (0.013, -0.037, 0.068)]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=100, gridspec_kw={"width_ratios": [1.7, 1]})
    for a in (ax, bx):
        _style(a, fig, t)
    w = 0.2
    for k, (name, col, vals) in enumerate(models):
        xs = [i + (k - 1.5) * w for i in range(len(sets))]
        ax.bar(xs, vals, w, color=t[col], label=name)
    ax.set_xticks(range(len(sets)), sets)
    ax.set_ylim(0.55, 0.80)
    ax.set_ylabel("AUROC (trained on all of CODA)", color=t["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper center", frameon=False, fontsize=9.5, ncol=2)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    ax.set_title("(a) Every model on the external cohorts", loc="left", color=t["ink"], fontsize=12,
                 fontweight="bold", pad=10)

    bx.grid(axis="y", visible=False)
    bx.grid(axis="x", color=t["grid"], lw=1)
    n = len(sets)
    for i, (d, lo, hi) in enumerate(gains):
        y = n - 1 - i
        col = t["s2"] if lo > 0 else t["muted"]
        bx.plot([lo, hi], [y, y], color=col, lw=2.4, solid_capstyle="round")
        bx.plot(d, y, "o", ms=8, color=col, mec=t["surface"], mew=2, zorder=5)
        bx.text(hi + 0.006, y, f"{d:+.3f}", va="center", color=t["ink"], fontsize=10, fontweight="bold")
    bx.axvline(0, color=t["muted"], lw=1.2, ls="--")
    bx.set_yticks(range(n), [s.replace("\n", " ") for s in sets][::-1])
    bx.set_xlim(-0.06, 0.14)
    bx.set_xlabel("multitask − questionnaire (95 % CI)", color=t["ink2"], fontsize=10.5)
    bx.set_title("(b) Confirmatory comparison (H1)", loc="left", color=t["ink"], fontsize=12,
                 fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=t["surface"])
    plt.close(fig)


def shortcut_svg(t, path):
    """Country shortcut test (report Figure 3a and Table 6)."""
    _rc()
    rows = [  # encoder, pooled (random split), within countries (random split), within held-out countries
        ("VGGish (pretrained)", 0.684, 0.530, 0.509),
        ("MFCC summary", 0.676, 0.540, 0.535),
        ("Published CODA features (261)", 0.696, 0.548, 0.548),
        ("OPERA-CT", 0.709, 0.578, 0.588),
        ("HeAR", 0.725, 0.621, 0.623),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=100)
    _style(ax, fig, t)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=t["grid"], lw=1)
    for i, (name, pooled, within, held) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([held, pooled], [y, y], color=t["axis"], lw=2, zorder=1)
        ax.plot(pooled, y, "o", ms=9, color=t["neutral"], mec=t["muted"], zorder=3,
                label="all countries mixed" if i == 0 else None)
        ax.plot(within, y, "o", ms=9, mfc=t["surface"], mec=t["s1"], mew=2, zorder=4,
                label="inside a training country" if i == 0 else None)
        ax.plot(held, y, "o", ms=9, color=t["s1"], mec=t["surface"], mew=1.5, zorder=5,
                label="inside a held-out country" if i == 0 else None)
        ax.text(pooled + 0.006, y, f"{pooled:.3f}", va="center", color=t["ink2"], fontsize=9.5)
        ax.text(min(held, within) - 0.008, y, f"{held:.3f}", va="center", ha="right", color=t["ink"],
                fontsize=9.5, fontweight="bold")
    ax.axvline(0.5, color=t["muted"], lw=1.2, ls="--")
    ax.axvline(0.690, color=t["s2"], lw=1.4, ls=":")
    ax.text(0.687, len(rows) - 0.45, "questionnaire inside a country (0.690)", color=t["s2"], fontsize=9.5,
            ha="right")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0.44, 0.76)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("cough-only AUROC on CODA (bold: inside a held-out country)", color=t["ink2"], fontsize=10.5)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    ax.set_title("Cough scores collapse once the country cannot help", loc="left", color=t["ink"],
                 fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None}, facecolor=t["surface"])
    plt.close(fig)


def main():
    os.makedirs(FIGURES, exist_ok=True)
    for mode, t in THEMES.items():
        with open(os.path.join(FIGURES, f"multitask-model-{mode}.svg"), "w", encoding="utf-8") as f:
            f.write(multitask_svg(t))
        gate4_svg(t, os.path.join(FIGURES, f"gate4-{mode}.svg"))
        shortcut_svg(t, os.path.join(FIGURES, f"country-shortcut-{mode}.svg"))
        with open(os.path.join(FIGURES, f"architecture-{mode}.svg"), "w", encoding="utf-8") as f:
            f.write(architecture_svg(t))
        baseline_svg(t, os.path.join(FIGURES, f"baseline-auroc-{mode}.svg"))
        probe_svg(t, os.path.join(FIGURES, f"probe-{mode}.svg"))
        gain_forest_svg(t, os.path.join(FIGURES, f"gain-forest-{mode}.svg"))
        context_svg(t, os.path.join(FIGURES, f"context-vs-tb-{mode}.svg"))
    print("Figures written to", FIGURES)


if __name__ == "__main__":
    main()
