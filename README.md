# Wave Lab

A real-time harmonic analyser in the browser: microphone input split into its component sine waves as it plays.

**[Live demo](https://paingheinhtet.com/wave-lab-analyzer/live.html)** (click Power and allow the microphone) ·
[synthetic signal, no microphone](https://paingheinhtet.com/wave-lab-analyzer/live.html#demo)

![Wave Lab screenshot](screenshot.png)

## At a glance

- **Decomposition:** each dominant frequency drawn as its own sine wave and labelled with its note (e.g. `440 Hz · A4`)
- **Spectrum** with the strongest peaks marked, plus **waveform** and **X-Y phase plot** (Lissajous figure)
- **Fourier resynthesis:** detected sines summed back (real DFT, phase-aligned) and overlaid on the input
- **Harmonics** H1 to H8, and **measurements:** level and peak (dB), fundamental, period, wavelength in air, spectral centroid, zero-crossing rate
- **Live filters:** low-pass, high-pass and band-pass
- **Song ID** through the [AudD](https://audd.io) API, manual or automatic
- **Sound classification:** YAMNet in the browser with TensorFlow.js (521 classes, no server)

## Status

Deployed and working at the live link; Song ID needs an AudD token until the optional relay in `api/` is deployed
(`ID_PROXY` in `live.html` is currently empty).

## How it works

- Plain HTML, CSS and JavaScript, no build step; everything runs client-side.
- Audio comes from the Web Audio API.
- `AnalyserNode` provides the FFT for the spectrum.
- A hand-written DFT provides phase for the resynthesis.
- All views are drawn to `<canvas>`.

## Repository layout

| Path | Contents |
|:--|:--|
| `live.html` | The web app |
| `index.html` | Redirect to `live.html` |
| `api/identify.js` | Optional Vercel relay for Song ID |
| `wave_lab.py` | Desktop version (matplotlib) with Fourier breakdown and a Laplace s-plane view |
| `build_colab.py` | Generates `wave_lab_colab.ipynb`: live spectrum, filters and pitch detection in Colab |

## Getting started

Browsers only allow microphone access from a secure context, so serve the folder rather than opening the file:

```bash
python3 -m http.server 8000
# open http://localhost:8000/live.html
```

Desktop version:

```bash
pip install numpy scipy matplotlib sounddevice soundfile
python3 wave_lab.py devices            # list microphones
python3 wave_lab.py live --device 3
```

<details>
<summary>Automatic Song ID</summary>

Press Power and play music. Once the signal has been steady for four seconds, the page records a clip and names the track.
It then waits before the next attempt (150 s after a match, 240 s if the same song comes back, 45 s after no match) so a
free AudD quota lasts. The AUTO ID button turns this off; the Identify button still works by hand.

</details>

<details>
<summary>Song ID token options</summary>

AudD needs a token. Three ways to avoid typing it each time:

- **Once per device.** A token pasted into the Song ID box is kept in browser storage and restored on the next visit. It is never committed.
- **Private bookmark.** Open `live.html?k=YOUR_TOKEN` once; the page stores the token and removes it from the address bar before the URL reaches the history. Keep that bookmark private, as it carries the key.
- **Relay.** `api/identify.js` is a Vercel function that holds the token in the server-side variable `AUDD_TOKEN`, accepts clips from this page's own origins only, limits each address to six identifications per ten minutes, and forwards the clip to AudD. Deploy it with the Vercel CLI from this folder, set `AUDD_TOKEN` in the project settings, and put the function's address in `ID_PROXY` at the top of the script in `live.html`. A pasted token still bypasses the relay and uses that user's own quota. Keep the AudD account on its free tier or set a spending cap.

</details>

## Licence

MIT (`LICENSE`).
