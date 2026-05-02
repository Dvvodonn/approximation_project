# FFT Audio Lab

Drag-and-drop dashboard for audio signal decomposition and reconstruction using
the Fourier Transform.

## What it does

On first launch the app **auto-downloads a small demo MP3** (cached in
`samples/`) and loads it immediately, so you can play with the dashboard
without supplying a file. Drop your own audio onto the uploader to replace it.

1. Load an audio file (WAV, FLAC, OGG, MP3, M4A).
2. Decompose it with the FFT (`scipy.fft.rfft`).
3. Manipulate the spectrum (low-pass, high-pass, band-pass, notch, or a linear
   bass↔treble tilt).
4. Reconstruct the time-domain signal with the inverse FFT (`scipy.fft.irfft`).
5. Visualize waveforms, log-frequency spectra with the filter mask overlaid,
   and spectrograms — original vs. processed, side by side.
6. Play back both versions and download the processed WAV.

## Run it

### Option A — one command (macOS / Linux)

```bash
bash run.sh
```

This creates a local `.venv`, installs the dependencies, and opens the dashboard
at <http://localhost:8501>.

### Option B — manual

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- MP3 / M4A loading uses `librosa`, which relies on `soundfile` (libsndfile
  ≥ 1.1) or `audioread`. WAV / FLAC / OGG always work out of the box. If MP3
  fails on your system, install `ffmpeg` (`brew install ffmpeg` on macOS) or
  convert to WAV first.
- Short clips (a few seconds) load fastest; long files still work but the FFT
  plot gets dense.
