"""
Exoplanet Detection — Gradio UI
Bharatiya Antariksh Hackathon 2026
"""

import gradio as gr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
from PIL import Image

# ── Import your pipeline and models ───────────────────────────────
# These classes must live alongside app.py OR be importable
from deployment import CNNPipelineISRO, traning_model, RandomForestModel

import torch
import joblib
import lightkurve as lk
import astropy.units as u

# ── Load models once ───────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cnn_model = traning_model().to(device)
cnn_model.load_state_dict(
    torch.load("weight/my_weights.pth", map_location=device)
)
cnn_model.eval()

rf_model = RandomForestModel()
rf_model.model  = joblib.load("weight/random_forest_model.pkl")

# ── Helper: make matplotlib figure → PIL image ────────────────────
def fig_to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    buf.seek(0)
    img = Image.open(buf).copy()
    plt.close(fig)
    return img


# ── Core prediction function ───────────────────────────────────────
def analyze_star(star_name: str):
    """
    Given a star name or TIC ID, downloads TESS data,
    runs the full pipeline, returns results + plots.
    """

    # ── 1. Validate input ──────────────────────────────────────────
    star_name = star_name.strip()
    if not star_name:
        return "Please enter a star name.", None, None

    # ── 2. Download TESS light curve ───────────────────────────────
    try:
        search = lk.search_lightcurve(star_name, mission="TESS")
        if len(search) == 0:
            return (
                f"❌ No TESS data found for '{star_name}'.\n"
                "Try: HD 209458, TOI-270, WASP-121, TIC 261136679",
                None, None
            )
        lc = search[0].download()
        if lc is None:
            return "❌ Download returned empty light curve.", None, None
    except Exception as e:
        return f"❌ Download error: {e}", None, None

    # ── 3. Run pipeline ────────────────────────────────────────────
    try:
        flux = lc.flux.value
        time = lc.time.value * u.day

        pipeline = CNNPipelineISRO(flux, time)
        pipeline.data_cleaner()
        pipeline.noise_remover(window_length=11)
        pipeline.bls_und_phase()
        pipeline.bind()
    except Exception as e:
        return f"❌ Pipeline error: {e}", None, None

    if not pipeline.statistic_values or not pipeline.extra_nfo:
        return "❌ Pipeline produced no output — star may have too little data.", None, None

    # ── 4. CNN prediction ──────────────────────────────────────────
    X_cnn = np.nan_to_num(np.array(pipeline.statistic_values))
    inp   = torch.tensor(X_cnn, dtype=torch.float32).unsqueeze(1).to(device)
    with torch.no_grad():
        cnn_prob = float(torch.sigmoid(cnn_model(inp)).cpu().numpy()[0][0])

    # ── 5. RF prediction ───────────────────────────────────────────
    X_rf     = np.array(pipeline.extra_nfo)
    rf_proba = rf_model.model.predict_proba(
        rf_model.scaler.transform(X_rf)
    )[0][1]                               # probability of planet class
    rf_pred  = int(rf_proba >= 0.5)

    # ── 6. Ensemble confidence ─────────────────────────────────────
    ensemble_prob   = 0.6 * cnn_prob + 0.4 * rf_proba
    planet_detected = ensemble_prob >= 0.5

    # ── 7. BLS parameters ──────────────────────────────────────────
    info          = pipeline.extra_nfo[0]
    best_period   = float(info[0])
    best_duration = float(info[1])
    depth         = float(info[4]) if len(info) > 4 else 0.0
    snr           = float(info[6]) if len(info) > 6 else 0.0

    # ── 8. Build result text ───────────────────────────────────────
    verdict  = "✅  PLANET CANDIDATE DETECTED" if planet_detected else "❌  NO PLANET DETECTED"
    conf_pct = round(ensemble_prob * 100, 1)

    result_text = f"""
{'='*48}
  {verdict}
{'='*48}
  Star:              {star_name}
  Ensemble Conf:     {conf_pct}%
  CNN Probability:   {round(cnn_prob*100,1)}%
  RF Probability:    {round(rf_proba*100,1)}%
{'─'*48}
  Orbital Period:    {round(best_period, 4)} days
  Transit Duration:  {round(best_duration*24, 2)} hours
  Transit Depth:     {round(depth*100, 4)}%
  SNR:               {round(snr, 2)}
{'─'*48}
  Data source:       TESS (via MAST / lightkurve)
  Pipeline:          BLS → Phase Fold → 1D CNN + RF
{'='*48}
"""

    # ── 9. Plot 1 — raw light curve ────────────────────────────────
    fig1, ax = plt.subplots(figsize=(10, 3.5))
    t_plot   = lc.time.value
    f_plot   = lc.flux.value
    ax.plot(t_plot, f_plot, "k.", ms=1, alpha=0.4)
    ax.set_xlabel("Time (BTJD days)", fontsize=11)
    ax.set_ylabel("Flux (e⁻/s)", fontsize=11)
    ax.set_title(f"Raw TESS Light Curve — {star_name}", fontsize=13)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    lc_img = fig_to_pil(fig1)

    # ── 10. Plot 2 — phase-folded binned curve ─────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    bin_centers = pipeline.bin_centers[0] if pipeline.bin_centers else None
    stat_vals   = pipeline.statistic_values[0]

    if bin_centers is not None:
        ax2.plot(bin_centers, stat_vals, "b.-", ms=4, lw=1.2)
        ax2.axhline(0, color="gray", linestyle="--", alpha=0.5)

        # Shade the transit region (around minimum)
        min_idx = np.nanargmin(stat_vals)
        ax2.axvspan(
            max(0, bin_centers[min_idx] - 0.03),
            min(1, bin_centers[min_idx] + 0.03),
            alpha=0.15, color="red", label="Transit region"
        )

    ax2.set_xlabel("Phase", fontsize=11)
    ax2.set_ylabel("Normalised Flux", fontsize=11)
    ax2.set_title(
        f"Phase-Folded Light Curve — P = {round(best_period, 3)} days",
        fontsize=13
    )
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    fold_img = fig_to_pil(fig2)

    return result_text, lc_img, fold_img


# ── Gradio Interface ────────────────────────────────────────────────
KNOWN_STARS = [
    "HD 209458",
    "TOI-270",
    "WASP-121",
    "TOI-700",
    "HD 189733",
    "KELT-9",
]

with gr.Blocks(
    title="Exoplanet Finder — BAH 2026",
    theme=gr.themes.Soft(primary_hue="blue"),
    css="""
    .title  { text-align: center; font-size: 2rem; font-weight: 700; color: #1e3a5f; }
    .sub    { text-align: center; color: #555; margin-bottom: 1rem; }
    .result { font-family: monospace; font-size: 0.92rem; }
    """
) as demo:

    # ── Header ──────────────────────────────────────────────────────
    gr.HTML("""
    <div class='title'>🪐 TESS Exoplanet Finder</div>
    <div class='sub'>
        Bharatiya Antariksh Hackathon 2026 &nbsp;|&nbsp;
        Real-time detection from NASA TESS light curves
    </div>
    """)

    # ── Input row ───────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=3):
            star_input = gr.Textbox(
                label="Enter Star Name or TIC ID",
                placeholder="e.g.  HD 209458   or   TIC 261136679   or   TOI-270",
                lines=1,
            )
        with gr.Column(scale=1):
            run_btn = gr.Button("🔭  Analyze Star", variant="primary", size="lg")

    # ── Quick example buttons ────────────────────────────────────────
    gr.Markdown("**Quick examples — click to load:**")
    with gr.Row():
        for s in KNOWN_STARS:
            gr.Button(s, size="sm").click(
                fn=lambda name=s: name,
                outputs=star_input
            )

    # ── Outputs ─────────────────────────────────────────────────────
    result_box = gr.Textbox(
        label="Detection Results",
        lines=16,
        elem_classes=["result"],
        interactive=False,
    )

    with gr.Row():
        lc_plot   = gr.Image(label="Raw Light Curve",         type="pil")
        fold_plot = gr.Image(label="Phase-Folded + Binned",   type="pil")

    # ── Footer ──────────────────────────────────────────────────────
    gr.Markdown("""
    ---
    **Pipeline:** Savitzky-Golay detrending → Box Least Squares period detection →
    Phase folding → Adaptive binning (101 bins) →
    1D CNN (shape) + Random Forest (physics) → Ensemble confidence score

    **Data:** Live TESS observations via [lightkurve](https://lightkurve.github.io) /
    [MAST](https://archive.stsci.edu)
    """)

    # ── Wire up button ───────────────────────────────────────────────
    run_btn.click(
        fn=analyze_star,
        inputs=[star_input],
        outputs=[result_box, lc_plot, fold_plot],
    )
    star_input.submit(
        fn=analyze_star,
        inputs=[star_input],
        outputs=[result_box, lc_plot, fold_plot],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)