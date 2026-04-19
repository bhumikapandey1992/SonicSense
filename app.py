"""
SonicSense — Gradio web app.

Launch locally:
    python app.py

Deploy to HuggingFace Spaces:
    - Push this repo to a Space (SDK: gradio)
    - Set HF_MODEL_REPO secret if loading weights from the Hub
    - The Space README front-matter is generated in Step 7
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
import gradio as gr
from transformers import Wav2Vec2FeatureExtractor

from config import cfg
from src.model.wav2vec2_emotion import SonicSenseModel


# ── constants ─────────────────────────────────────────────────────────────────

EMOTIONS    = cfg.data.EMOTIONS
TARGET_SR   = cfg.data.sample_rate          # 16 000 Hz
MAX_SAMPLES = int(TARGET_SR * cfg.data.max_duration)   # 80 000

EMOTION_EMOJI = {
    "neutral":   "😐",
    "calm":      "😌",
    "happy":     "😄",
    "sad":       "😢",
    "angry":     "😠",
    "fearful":   "😨",
    "disgusted": "🤢",
    "surprised": "😲",
}

EMOTION_COLOR = {
    "neutral":   "#9E9E9E",
    "calm":      "#64B5F6",
    "happy":     "#FFD54F",
    "sad":       "#5C6BC0",
    "angry":     "#EF5350",
    "fearful":   "#AB47BC",
    "disgusted": "#66BB6A",
    "surprised": "#FF7043",
}

# ── model loading ─────────────────────────────────────────────────────────────

def _load_model() -> Optional[SonicSenseModel]:
    ckpt = cfg.app.model_checkpoint
    hf_repo = os.environ.get("HF_MODEL_REPO", "")

    if ckpt.exists():
        print(f"Loading checkpoint from {ckpt}")
        model = SonicSenseModel.load(ckpt, cfg.model)
        model.eval()
        return model

    if hf_repo:
        from huggingface_hub import hf_hub_download
        print(f"Downloading checkpoint from HF Hub: {hf_repo}")
        local = hf_hub_download(repo_id=hf_repo, filename="best_model.pt")
        model = SonicSenseModel.load(local, cfg.model)
        model.eval()
        return model

    print("WARNING: No checkpoint found. Running in demo mode (random predictions).")
    return None


DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL     = _load_model()
if MODEL is not None:
    MODEL.to(DEVICE)

FEATURE_EXTRACTOR = Wav2Vec2FeatureExtractor.from_pretrained(
    cfg.model.pretrained_name,
    return_attention_mask=False,
)

# ── audio preprocessing ───────────────────────────────────────────────────────

def _preprocess(audio_input: Tuple[int, np.ndarray]) -> torch.Tensor:
    """
    Accepts the (sample_rate, array) tuple that Gradio delivers for type='numpy'.
    Returns a (1, T) float32 tensor ready for the model.
    """
    sr, array = audio_input

    # Gradio can return int16 — normalise to float32 [-1, 1]
    if array.dtype != np.float32:
        array = array.astype(np.float32)
        if np.abs(array).max() > 1.0:
            array /= 32768.0

    # Stereo → mono
    if array.ndim == 2:
        array = array.mean(axis=1)

    waveform = torch.from_numpy(array).unsqueeze(0)   # (1, T)

    # Resample if needed
    if sr != TARGET_SR:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SR)
        waveform  = resampler(waveform)

    # Pad / centre-crop to fixed length
    n = waveform.shape[1]
    if n >= MAX_SAMPLES:
        start    = (n - MAX_SAMPLES) // 2
        waveform = waveform[:, start : start + MAX_SAMPLES]
    else:
        waveform = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - n))

    # Feature extractor normalises the waveform (mean / std)
    inputs = FEATURE_EXTRACTOR(
        waveform.squeeze(0).numpy(),
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=False,
    )
    return inputs["input_values"]   # (1, T)

# ── inference ─────────────────────────────────────────────────────────────────

_SILENCE_THRESHOLD = 0.002   # RMS below this → treat as silence

_SILENCE_CARD = """
<div style='
    background: #1a1a2e; border: 1.5px solid #334155;
    border-radius: 16px; padding: 28px 20px;
    text-align: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
'>
  <div style='font-size:3rem'>🎤</div>
  <div style='color:#f59e0b;font-size:1.2rem;font-weight:700;margin:10px 0 6px'>
    No Speech Detected
  </div>
  <div style='color:#64748b;font-size:0.9rem;line-height:1.6'>
    The audio is too quiet or silent.<br>
    Please speak clearly for 2–5 seconds and try again.
  </div>
</div>
"""

def _rms(array: np.ndarray) -> float:
    return float(np.sqrt(np.mean(array.astype(np.float32) ** 2)))


def predict(audio_input: Optional[Tuple]) -> Tuple[str, plt.Figure]:
    """
    Core inference function called by the Gradio interface.

    Returns:
        html_card  — styled HTML string for gr.HTML
        fig        — matplotlib figure for gr.Plot
    """
    if audio_input is None:
        raise gr.Error("Please record or upload an audio clip first.")

    sr, array = audio_input

    # Normalise int16 → float32 for energy check
    arr_f32 = array.astype(np.float32)
    if np.abs(arr_f32).max() > 1.0:
        arr_f32 /= 32768.0
    if arr_f32.ndim == 2:
        arr_f32 = arr_f32.mean(axis=1)

    if _rms(arr_f32) < _SILENCE_THRESHOLD:
        empty_fig = _make_bar_chart(np.ones(len(EMOTIONS)) / len(EMOTIONS))
        return _SILENCE_CARD, empty_fig

    if MODEL is None:
        probs = np.random.dirichlet(np.ones(len(EMOTIONS)))
    else:
        input_values = _preprocess(audio_input).to(DEVICE)
        with torch.no_grad():
            logits = MODEL(input_values)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    order       = np.argsort(probs)[::-1]
    top_emotion = EMOTIONS[order[0]]
    top_color   = EMOTION_COLOR[top_emotion]
    top_prob    = probs[order[0]]

    # ── runner-up pills ───────────────────────────────────────────────────────
    pills = ""
    for idx in order[1:4]:
        e = EMOTIONS[idx]
        p = probs[idx]
        pills += (
            f"<span style='"
            f"display:inline-flex;align-items:center;gap:4px;"
            f"background:{EMOTION_COLOR[e]}22;border:1px solid {EMOTION_COLOR[e]}66;"
            f"color:{EMOTION_COLOR[e]};border-radius:20px;padding:3px 10px;"
            f"font-size:0.78rem;font-weight:600;margin:2px'>"
            f"{EMOTION_EMOJI[e]} {e} {p:.0%}"
            f"</span>"
        )

    # ── arc-style confidence ring using SVG ───────────────────────────────────
    pct   = int(top_prob * 100)
    circ  = 2 * 3.14159 * 45          # circumference r=45
    dash  = top_prob * circ
    ring  = (
        f"<svg width='120' height='120' viewBox='0 0 100 100' style='margin:8px auto;display:block'>"
        f"<circle cx='50' cy='50' r='45' fill='none' stroke='#e8e8f0' stroke-width='8'/>"
        f"<circle cx='50' cy='50' r='45' fill='none' stroke='{top_color}' stroke-width='8' "
        f"stroke-linecap='round' stroke-dasharray='{dash:.1f} {circ:.1f}' "
        f"transform='rotate(-90 50 50)' style='transition:stroke-dasharray 0.6s ease'/>"
        f"<text x='50' y='45' text-anchor='middle' font-size='18' font-weight='700' fill='{top_color}'>{pct}%</text>"
        f"<text x='50' y='62' text-anchor='middle' font-size='9' fill='#888'>confidence</text>"
        f"</svg>"
    )

    html_card = f"""
    <div style='
        background: linear-gradient(135deg, {top_color}18 0%, {top_color}08 100%);
        border: 1.5px solid {top_color}55;
        border-radius: 16px; padding: 20px 16px 16px;
        box-shadow: 0 4px 24px {top_color}22;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    '>
      <div style='font-size:3rem;text-align:center;line-height:1'>{EMOTION_EMOJI[top_emotion]}</div>
      <div style='text-align:center;font-size:1.6rem;font-weight:800;
                  color:{top_color};letter-spacing:2px;margin:6px 0 0'>
        {top_emotion.upper()}
      </div>
      {ring}
      <div style='text-align:center;margin:8px 0 4px;color:#666;font-size:0.8rem;font-weight:600;
                  text-transform:uppercase;letter-spacing:1px'>Also detected</div>
      <div style='text-align:center'>{pills}</div>
    </div>
    """

    fig = _make_bar_chart(probs)
    return html_card, fig


def _make_bar_chart(probs: np.ndarray) -> plt.Figure:
    order   = np.argsort(probs)[::-1]
    # No emoji in matplotlib labels — emoji glyphs are missing from DejaVu Sans
    names   = [EMOTIONS[i].capitalize() for i in order]
    values  = probs[order]
    colours = [EMOTION_COLOR[EMOTIONS[i]] for i in order]

    BG    = "#0f0f1a"
    PANEL = "#1a1a2e"

    fig, ax = plt.subplots(figsize=(7, 4.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    # Bars sorted highest → top
    bars = ax.barh(
        names[::-1], values[::-1],
        color=colours[::-1],
        edgecolor="none",
        height=0.55,
    )

    # Subtle glow: a wider, very-transparent duplicate bar
    for bar, col in zip(bars, colours[::-1]):
        ax.barh(
            bar.get_y() + bar.get_height() / 2,
            bar.get_width(),
            height=0.75,
            color=col, alpha=0.15, edgecolor="none",
        )

    # Value labels
    for bar, val in zip(bars, values[::-1]):
        x = bar.get_width()
        ax.text(
            min(x + 0.012, 0.97),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1%}",
            va="center", ha="left",
            fontsize=9.5, fontweight="bold",
            color="white",
        )

    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Confidence", fontsize=10, color="#aaa", labelpad=6)
    ax.set_title("Emotion Probability Distribution",
                 fontsize=12, color="white", pad=12, fontweight="600")

    ax.tick_params(axis="y", labelsize=10, colors="white", length=0)
    ax.tick_params(axis="x", labelsize=8,  colors="#666",  length=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#ffffff12", linewidth=0.8)

    plt.tight_layout(pad=1.4)
    return fig

# ── Gradio UI ─────────────────────────────────────────────────────────────────

_CSS = """
/* ── global ────────────────────────────────────────────────── */
:root {
  --radius: 14px;
  --shadow: 0 8px 32px rgba(0,0,0,.18);
}
body, .gradio-container {
  background: #0d0d1a !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  max-width: 100% !important;
  padding: 0 !important;
  margin: 0 !important;
}
.gradio-container > .main,
.gradio-container > .main > .wrap,
.contain {
  max-width: 100% !important;
  padding-left: 24px !important;
  padding-right: 24px !important;
}
footer { display: none !important; }

/* ── hero banner ───────────────────────────────────────────── */
#hero {
  background: linear-gradient(135deg, #1a0533 0%, #0d1b4b 50%, #0a2a1f 100%);
  border-radius: var(--radius);
  padding: 36px 24px 28px;
  margin-bottom: 20px;
  text-align: center;
  border: 1px solid #ffffff12;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
}
#hero::before {
  content: '';
  position: absolute; inset: 0;
  background: radial-gradient(ellipse at 30% 50%, #7c3aed22, transparent 60%),
              radial-gradient(ellipse at 70% 50%, #0ea5e922, transparent 60%);
  pointer-events: none;
}
#hero-title {
  font-size: 2.6rem; font-weight: 800;
  background: linear-gradient(90deg, #a78bfa, #38bdf8, #34d399);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text;
  margin: 0 0 6px; letter-spacing: -1px;
}
#hero-sub {
  color: #94a3b8; font-size: 1rem; margin: 0 0 18px;
  letter-spacing: 0.5px;
}
.emotion-chip {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 4px 10px; border-radius: 20px; margin: 3px;
  font-size: 0.75rem; font-weight: 600;
  border: 1px solid currentColor;
  opacity: 0.85;
}

/* ── panels ────────────────────────────────────────────────── */
.panel-card {
  background: #13132a !important;
  border: 1px solid #ffffff14 !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow) !important;
  padding: 16px !important;
}

/* ── audio widget ──────────────────────────────────────────── */
.gr-audio-recorder, .gr-audio {
  border-radius: 10px !important;
  overflow: hidden !important;
}

/* ── analyse button ────────────────────────────────────────── */
#analyse-btn {
  background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
  color: white !important;
  border: none !important;
  border-radius: 10px !important;
  font-size: 1rem !important;
  font-weight: 700 !important;
  padding: 12px !important;
  letter-spacing: 0.5px !important;
  box-shadow: 0 4px 15px #7c3aed44 !important;
  transition: transform .15s, box-shadow .15s !important;
  width: 100% !important;
}
#analyse-btn:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 6px 24px #7c3aed66 !important;
}

/* ── tips accordion ────────────────────────────────────────── */
.gr-accordion {
  background: #0d0d1a !important;
  border: 1px solid #ffffff0f !important;
  border-radius: 10px !important;
}
.gr-accordion .label-wrap { color: #94a3b8 !important; }

/* ── result / plot labels ──────────────────────────────────── */
.gr-form > label, .block > label {
  color: #94a3b8 !important;
  font-size: 0.8rem !important;
  text-transform: uppercase !important;
  letter-spacing: 1px !important;
}

/* ── section divider ───────────────────────────────────────── */
.section-label {
  color: #475569; font-size: 0.7rem;
  text-transform: uppercase; letter-spacing: 1.5px;
  margin: 12px 0 6px; font-weight: 600;
}
"""

_EXAMPLES_DIR = Path(__file__).parent / "data" / "examples"

def _example_files() -> list:
    if _EXAMPLES_DIR.exists():
        return [[str(p)] for p in sorted(_EXAMPLES_DIR.glob("*.wav"))[:6]]
    return []


def _hero_html() -> str:
    chips = "".join(
        f"<span class='emotion-chip' style='color:{EMOTION_COLOR[e]};border-color:{EMOTION_COLOR[e]}'>"
        f"{EMOTION_EMOJI[e]} {e}</span>"
        for e in EMOTIONS
    )
    demo_badge = (
        "<span style='display:inline-block;background:#ef444422;color:#f87171;"
        "border:1px solid #f8717155;border-radius:6px;padding:2px 8px;"
        "font-size:0.7rem;font-weight:700;margin-bottom:12px'>DEMO MODE — random predictions</span><br>"
        if MODEL is None else ""
    )
    return f"""
    <div id='hero'>
      <div id='hero-title'>🎙️ SonicSense</div>
      <div id='hero-sub'>Audio Emotion Recognition &nbsp;·&nbsp; Powered by Wav2Vec2</div>
      {demo_badge}
      <div>{chips}</div>
    </div>
    """


with gr.Blocks(css=_CSS, title="SonicSense") as demo:

    gr.HTML(_hero_html())

    with gr.Row(equal_height=False):
        # ── left: input ───────────────────────────────────────────────────────
        with gr.Column(scale=5, elem_classes="panel-card"):
            gr.HTML("<div class='section-label'>Audio Input</div>")
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Record or upload speech  (WAV / MP3 / OGG)",
                show_download_button=False,
            )
            predict_btn = gr.Button(
                "✦  Analyse Emotion",
                elem_id="analyse-btn",
                variant="primary",
            )
            with gr.Accordion("Tips for best results", open=False):
                gr.HTML("""
                <ul style='color:#94a3b8;font-size:0.85rem;line-height:1.8;margin:4px 0;padding-left:18px'>
                  <li>Speak naturally for <b style='color:#e2e8f0'>2 – 5 seconds</b></li>
                  <li>Minimise background noise</li>
                  <li>Hold mic <b style='color:#e2e8f0'>15 – 20 cm</b> from your mouth</li>
                  <li>Trained on English speech — other languages may work with lower accuracy</li>
                </ul>
                """)

        # ── right: outputs ────────────────────────────────────────────────────
        with gr.Column(scale=7, elem_classes="panel-card"):
            gr.HTML("<div class='section-label'>Prediction</div>")
            label_out = gr.HTML()
            gr.HTML("<div class='section-label' style='margin-top:16px'>All Emotion Probabilities</div>")
            plot_out  = gr.Plot(show_label=False)

    examples = _example_files()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=audio_input,
            label="Try an example clip",
        )

    gr.HTML("""
    <div style='text-align:center;color:#334155;font-size:0.75rem;margin-top:14px;padding-bottom:4px'>
      Built with PyTorch &nbsp;·&nbsp; HuggingFace Transformers &nbsp;·&nbsp; Gradio
      &nbsp;|&nbsp; Dataset: RAVDESS
      &nbsp;|&nbsp; <a href='https://github.com/your-repo/SonicSense'
        style='color:#475569' target='_blank'>GitHub ↗</a>
    </div>
    """)

    predict_btn.click(fn=predict, inputs=[audio_input], outputs=[label_out, plot_out])
    audio_input.stop_recording(fn=predict, inputs=[audio_input], outputs=[label_out, plot_out])


def _patch_gradio_client() -> None:
    """
    Gradio 4.44.1 + Python 3.9 bug: json_schema_to_python_type in
    gradio_client/utils.py crashes when additionalProperties is a boolean
    (valid JSON Schema) because it does `if "const" in schema` on a bool.

    The crash happens in Gradio's /info ASGI route *before* launch() verifies
    the server is reachable, so the server never passes its own health-check.

    Fix: wrap the three functions in the call stack so any non-dict schema is
    treated as "Any" and APIInfoParseError is swallowed cleanly.
    """
    import gradio_client.utils as _gcu

    # 1. get_type — lowest-level function, fails on boolean schemas
    _orig_get_type = _gcu.get_type
    def _safe_get_type(schema):
        if not isinstance(schema, dict):
            return "Any"
        return _orig_get_type(schema)
    _gcu.get_type = _safe_get_type

    # 2. _json_schema_to_python_type — catches APIInfoParseError mid-recursion
    _orig_inner = _gcu._json_schema_to_python_type
    def _safe_inner(schema, defs=None):
        if not isinstance(schema, dict):
            return "Any"
        try:
            return _orig_inner(schema, defs)
        except Exception:
            return "Any"
    _gcu._json_schema_to_python_type = _safe_inner

    # 3. Public wrapper — last safety net so /info never returns 500
    _orig_outer = _gcu.json_schema_to_python_type
    def _safe_outer(schema):
        try:
            return _orig_outer(schema)
        except Exception:
            return "Any"
    _gcu.json_schema_to_python_type = _safe_outer


if __name__ == "__main__":
    _patch_gradio_client()
    demo.launch(
        server_name="127.0.0.1",
        server_port=cfg.app.server_port,
        share=cfg.app.share,
        show_api=False,
    )
