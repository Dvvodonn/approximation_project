"""FFT Audio Lab — drag-and-drop dashboard for Fourier-based audio decomposition,
filtering, and reconstruction. Run with: streamlit run app.py"""

import io
import urllib.request
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.fft import irfft, rfft, rfftfreq

SAMPLE_DIR = Path(__file__).parent / "samples"
SAMPLE_DIR.mkdir(exist_ok=True)
# Stable demo MP3s. We try them in order and fall back to a librosa example
# if none are reachable (so the app always has audio to play with).
SAMPLE_URLS = [
    ("sample.mp3",
     "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3"),
]


@st.cache_data(show_spinner="Downloading sample audio...")
def fetch_sample_audio() -> Path:
    """Return a local path to a preloaded audio file. Downloads on first run,
    caches afterwards. Falls back to a bundled librosa example if the network
    fetch fails."""
    for name, url in SAMPLE_URLS:
        path = SAMPLE_DIR / name
        if path.exists() and path.stat().st_size > 0:
            return path
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fft-audio-lab/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r, open(path, "wb") as f:
                f.write(r.read())
            if path.stat().st_size > 0:
                return path
        except Exception:
            if path.exists():
                path.unlink(missing_ok=True)
            continue
    # Final fallback: librosa ships small example clips that auto-download
    # via pooch and cache locally.
    return Path(librosa.example("trumpet"))

st.set_page_config(page_title="FFT Audio Lab", layout="wide")
st.title("Audio Signal Decomposition & Reconstruction")
st.caption(
    "Drop an audio file, decompose it with the FFT, manipulate frequencies, "
    "and reconstruct the signal with the inverse FFT."
)


@st.cache_data(show_spinner=False)
def load_audio(file_bytes: bytes, name: str):
    """Load audio to mono float32 at native sample rate."""
    data, sr = librosa.load(io.BytesIO(file_bytes), sr=None, mono=True)
    return data.astype(np.float32), int(sr)


def to_wav_bytes(samples: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def build_mask(freqs: np.ndarray, mode: str, low: float, high: float,
               gain_low: float, gain_high: float) -> np.ndarray:
    mask = np.ones_like(freqs, dtype=np.float32)
    if mode == "Low-pass":
        mask[freqs > high] = 0.0
    elif mode == "High-pass":
        mask[freqs < low] = 0.0
    elif mode == "Band-pass":
        mask[(freqs < low) | (freqs > high)] = 0.0
    elif mode == "Band-stop (notch)":
        mask[(freqs >= low) & (freqs <= high)] = 0.0
    elif mode == "Tilt (bass/treble gain)":
        # linear interpolation of gain across spectrum
        if freqs.max() > 0:
            t = freqs / freqs.max()
            mask = (1 - t) * gain_low + t * gain_high
    return mask


uploaded = st.file_uploader(
    "Drag and drop an audio file here (WAV, FLAC, OGG, MP3, M4A) "
    "— or skip to use the preloaded sample",
    type=["wav", "flac", "ogg", "mp3", "m4a"],
    accept_multiple_files=False,
)

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    file_name = uploaded.name
else:
    sample_path = fetch_sample_audio()
    file_bytes = sample_path.read_bytes()
    file_name = sample_path.name
    st.success(
        f"Using preloaded sample **{file_name}**. Drop your own file above to replace it."
    )

data, sr = load_audio(file_bytes, file_name)
duration = len(data) / sr
nyq = sr // 2

c1, c2, c3 = st.columns(3)
c1.metric("Sample rate", f"{sr} Hz")
c2.metric("Duration", f"{duration:.2f} s")
c3.metric("Samples", f"{len(data):,}")

st.sidebar.header("Frequency-domain filter")
mode = st.sidebar.selectbox(
    "Mode",
    ["None", "Low-pass", "High-pass", "Band-pass", "Band-stop (notch)",
     "Tilt (bass/treble gain)"],
)

low = st.sidebar.slider("Low cutoff (Hz)", 0, nyq, min(200, nyq))
high = st.sidebar.slider("High cutoff (Hz)", 0, nyq, min(4000, nyq))
gain_low = st.sidebar.slider("Bass gain (tilt mode)", 0.0, 4.0, 1.0, 0.1)
gain_high = st.sidebar.slider("Treble gain (tilt mode)", 0.0, 4.0, 1.0, 0.1)

if low > high and mode in {"Band-pass", "Band-stop (notch)"}:
    st.sidebar.warning("Low cutoff is above high cutoff — swapping for the filter.")
    low, high = high, low

# --- FFT / inverse FFT ---
spectrum = rfft(data)
freqs = rfftfreq(len(data), 1.0 / sr)
mask = build_mask(freqs, mode, low, high, gain_low, gain_high)
spectrum_proc = spectrum * mask
processed = irfft(spectrum_proc, n=len(data)).astype(np.float32)

# Avoid clipping on download/playback
peak = float(np.max(np.abs(processed))) or 1.0
if peak > 1.0:
    processed = processed / peak

# --- Plots ---
def plot_waveforms(orig, proc, sr):
    t = np.arange(len(orig)) / sr
    fig, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
    axes[0].plot(t, orig, linewidth=0.6)
    axes[0].set_title("Original waveform")
    axes[0].set_ylabel("Amplitude")
    axes[1].plot(t, proc, linewidth=0.6, color="tab:orange")
    axes[1].set_title("Reconstructed waveform")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")
    fig.tight_layout()
    return fig


def plot_spectra(freqs, spec_orig, spec_proc, mask):
    eps = 1e-12
    mag_orig = 20 * np.log10(np.abs(spec_orig) + eps)
    mag_proc = 20 * np.log10(np.abs(spec_proc) + eps)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(freqs, mag_orig, linewidth=0.6, label="Original", alpha=0.7)
    ax.plot(freqs, mag_proc, linewidth=0.6, label="Processed",
            alpha=0.8, color="tab:orange")
    ax.set_xscale("log")
    ax.set_xlim(20, freqs.max())
    ax.set_xlabel("Frequency (Hz, log)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Frequency spectrum")
    ax.legend(loc="upper right")
    ax2 = ax.twinx()
    ax2.plot(freqs, mask, color="tab:green", linewidth=1.2,
             linestyle="--", alpha=0.6, label="Filter mask")
    ax2.set_ylabel("Filter gain")
    ax2.set_ylim(-0.05, max(1.05, float(mask.max()) + 0.05))
    fig.tight_layout()
    return fig


def plot_spectrogram(samples, sr, title):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    n_fft = 1024 if len(samples) >= 1024 else max(64, 2 ** int(np.log2(len(samples))))
    S = np.abs(librosa.stft(samples, n_fft=n_fft, hop_length=n_fft // 4))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_db, sr=sr, x_axis="time",
                                   y_axis="log", ax=ax, cmap="magma")
    ax.set_title(title)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    return fig


st.subheader("Waveforms")
st.pyplot(plot_waveforms(data, processed, sr))

st.subheader("Frequency spectrum (FFT) and filter mask")
st.pyplot(plot_spectra(freqs, spectrum, spectrum_proc, mask))

st.subheader("Spectrograms")
sg1, sg2 = st.columns(2)
with sg1:
    st.pyplot(plot_spectrogram(data, sr, "Original"))
with sg2:
    st.pyplot(plot_spectrogram(processed, sr, "Reconstructed"))

# --- Playback ---
st.subheader("Listen")
left, right = st.columns(2)
with left:
    st.markdown("**Original**")
    st.audio(to_wav_bytes(data, sr), format="audio/wav")
with right:
    st.markdown("**Reconstructed**")
    st.audio(to_wav_bytes(processed, sr), format="audio/wav")

st.download_button(
    "Download processed audio (WAV)",
    data=to_wav_bytes(processed, sr),
    file_name=f"processed_{file_name.rsplit('.', 1)[0]}.wav",
    mime="audio/wav",
)

with st.expander("How it works"):
    st.markdown(
        "1. **Load** the audio into a 1-D array of samples at its native sample rate.\n"
        "2. **Decompose** it with the real-valued FFT (`scipy.fft.rfft`) into complex "
        "coefficients indexed by frequency bin.\n"
        "3. **Manipulate** the spectrum by multiplying it with a frequency-domain "
        "mask (low/high/band-pass, notch, or a linear bass↔treble tilt).\n"
        "4. **Reconstruct** the time-domain signal with the inverse FFT "
        "(`scipy.fft.irfft`).\n"
        "5. **Compare** waveforms, spectra, and spectrograms — and listen to both."
    )
