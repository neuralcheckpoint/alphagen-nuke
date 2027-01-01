![Medratools](brand/wordmark.png)

# Alpha Gen for Nuke

**Medratools > Alpha Gen** is a Nuke node that pulls a matte of the main subject out of a plate with Lightricks' **LTX-2.5 Alpha Gen** IC-LoRA. The model runs in a local ComfyUI; the node stages the plate, queues the job, and brings the matte back as a 16-bit float linear EXR sequence in `rgba.alpha` (or the node's own layer), with optional clean foreground edge colour (`fg.red/green/blue`). You apply it to your original plate; it does not replace the image.

Optional **Subject points** and **Analyze people** use **SAM 3.1**, through ComfyUI's own port of it, to track chosen subjects or every person in the shot and crop (or focus) the generated matte.

![Alpha Gen node panel](docs/node-panel.png)

## What is new in 2.0.0

- **Video-only LTX-2.5 graph:** removes the Audio VAE and silent audio track, cutting weights to 4 files (~39 GB) and using `yuv444p` input staging.
- **16-bit float linear EXR output:** uses ComfyUI's `SaveImageAdvanced` (`format="exr"`, `16-bit float`, `input_color_space="linear"`) automatically when available, with automatic fallback to PNG.
- **Optional 15-step Dev model (`Best (768 Dev)`):** adds `medratools models --dev` and the **Best (768 Dev)** profile (`ModelSamplingLTXV` + `RescaleCFG` + `LTXVScheduler`, 15 steps `euler`) for finer hair and small-silhouette edges.
- **Clean edge colour (`fg.red/green/blue`):** pure NumPy/SciPy edge colour estimation that removes background spill on semi-transparent borders while leaving the solid interior bit-identical (preserving HDR values above 1.0).
- **Focus on subject (ROI):** crops LTX processing to the selected subject's expanded bounding box (+25%, min 64 px) so smaller subjects receive higher effective resolution.
- **3-layer decoupled cache:** separates raw LTX mattes (`.alphagen-ltx-raw/`), SAM click tracks (`.alphagen-sam-clicks/`), and final CPU composition. Toggling **clean edge colour** or changing subject selection reuses the raw LTX matte on CPU in seconds without touching the GPU.
- **Pinned chunk seam mode:** adds `pinned` (81-frame chunks pinning frame 0 to the previous chunk via `LTXVImgToVideoInplace`) alongside the default `overlap` (121-frame blended chunks).
- **Automatic ComfyUI accelerations:** enables `ModelAttentionBackend` (`comfy kitchen attention`) when supported, and automatically skips Gemma 12B if `models/embeddings/alphagen_empty_cond_ltx25.safetensors` is present and `LTXVLoadConditioning` is available.
- **SAM 3.1 built into ComfyUI:** replaces the separate `RotoTrack` / SAM 2.1 environment with ComfyUI's native SAM 3.1 (`sam3.1_multiplex_fp16.safetensors`, 1.7 GB, no second `.venv`).

## What it does

Left: plate. Middle: Alpha Gen matte. Right: the plate keyed over green with that matte. Automatic subject selection, 544 px, seed 1234, no manual cleanup.

![Two actors](docs/matte-two-actors.jpg)
![Street](docs/matte-street.jpg)
![Three actors](docs/matte-three-actors.jpg)

In the second shot the railing in front of the legs is left out of the matte, as it should be. Hair and the props held by the actors keep soft edges. Check edges and occlusions on your own plates before delivery; this is a generated matte, not ground truth.

*Footage: Tears of Steel (CC) Blender Foundation, mango.blender.org, CC BY 3.0.*

## Requirements

- Windows 10/11 or Linux, x86-64
- Nuke with Python 3 (tested on Linux with Nuke 13.2, 15.2 and 17.1)
- NVIDIA GPU with a driver that supports CUDA 13.0 (R580 or newer). 24 GB is recommended. A memory budget of about 8 GB was simulated at 544 px on a 24 GB card; a physical 8 GB card has not been tested.
- About 60 GB of free disk: ~39 GB of LTX-2.5 weights (plus ~20 GB if you add the optional Dev transformer) and ~10 GB of Python environments. Optional SAM 3.1 adds ~1.7 GB.
- 32 GB of RAM is a cautious starting point (a 72-frame test used 28.8 GB).
- A Hugging Face account

## Install

Download `Medratools-AlphaGen-2.0.0.zip` from [Releases](https://github.com/neuralcheckpoint/alphagen-nuke/releases) or clone this repository somewhere permanent (the Nuke menu points to it), then run the steps in order:

| Step | Windows | Linux |
| --- | --- | --- |
| 1. Engine, backend, Nuke menu | `install.bat` | `./medratools.sh install` |
| 2. Model weights (~39 GB; add `--dev` for optional 15-step Dev model) | `download_models.bat` | `./medratools.sh models` |
| 3. Start the backend (leave it running while you use Nuke) | `start_backend.bat` | `./medratools.sh backend` |
| Optional: Subject points and Analyze people (SAM 3.1) | `medratools.bat sam` | `./medratools.sh sam` |

1. **install** sets up [uv](https://docs.astral.sh/uv/) if needed, creates the engine environment in `AlphaGen/.venv`, installs ComfyUI and ComfyUI-LTXVideo at their tested versions in `ComfyUI/`, and adds two lines ending in `# Medratools` to `~/.nuke/init.py` (`%USERPROFILE%\.nuke\init.py` on Windows).
   - To reuse an existing ComfyUI: `install --comfyui <path>`. It needs ComfyUI 0.38 or newer (0.48+ recommended for `SaveImageAdvanced` EXR and `ModelAttentionBackend`) and the `ComfyUI-LTXVideo` custom nodes.
   - Another port: `install --port 8190`.
2. **models** needs you to accept the terms with your Hugging Face account on [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and [Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen) first. It asks for a token if you are not logged in, skips files already present, and can be re-run after an interruption. Pass `--dev` (`medratools.bat models --dev` or `./medratools.sh models --dev`) to also download the optional 15-step Dev transformer used by **Best (768 Dev)**.
3. **backend** runs ComfyUI on `127.0.0.1:8188`. Run `medratools check` (`./medratools.sh check` or `medratools.bat check`) to confirm that weights, server and LTX nodes are ready.
4. **sam** is optional. It downloads and verifies `sam3.1_multiplex_fp16.safetensors` from [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) into ComfyUI's `models/checkpoints`. No login is needed and no second Python environment is created. Without it the node still works in automatic-selection mode.

Restart Nuke after step 1. **Uninstall:** remove the two `# Medratools` lines from `init.py` and delete the folder.

## Use

1. With the backend running, add **Medratools > Alpha Gen** after a plate.
2. Leave **source** on Auto for a connected Read; choose Render input to include upstream nodes.
3. Set the frame range and **quality profile** (**Economy (544)**, **Quality (768)**, **Best (768 Dev)**, or **Manual**).
4. Optional: enable **clean edge colour** to estimate clean foreground RGB on semi-transparent borders (`fg.red/green/blue`, applied to `rgba.rgb` when output is alpha while keeping the solid interior untouched). Enable **focus on subject** to crop LTX processing around the selected subject. Under **Advanced**, choose **model variant** (`distilled` or `dev`) and **seam mode** (`overlap` 121f blended or `pinned` 81f first-frame pinned).
5. Optional: in **Subjects**, press **+ point** and drag the point onto the person or object you want, on the frame where you place it. **+ subject** adds another subject, **exclude** leaves an area out, and **Preview selection** tints the tracked selection in the output so you can check it before the expensive step. Turn **show preview** off before rendering.
6. Press **Compute**. The first run after starting the backend loads ~39 GB of weights before the first step.
7. Use the matte as the alpha of the original plate and refine it where needed. **Recompute all** ignores the cache.

No terminal needed for the backend: the node panel has **Start backend**, **Stop backend** and **Check backend** buttons. Stop refuses while the ComfyUI queue is busy. From a shell: `python -m alphagen --backend start|stop|status`.

CLI (this is what the node runs):

```bash
python -m alphagen --input plate.####.exr --output alpha.####.exr --first 1001 --last 1072 \
  --resolution 768 --model-variant dev --seam-mode overlap --clean-edges --focus-subject \
  --subject 1001 640 300
```

`--subject FRAME X Y` is repeatable; X and Y are plate pixels from the top-left.

The panel and installer follow the system language (English or Portuguese). Set `MEDRATOOLS_LANG` to `pt` or `en` to force one.

### Quality profiles

| Profile | Processing short edge | Model variant | VAE decode |
| --- | --- | --- | --- |
| Manual | Advanced setting: 544, 768 or 1088 | Advanced (`distilled` or `dev`) | Advanced small-tile override; automatic small tiles on GPUs up to 8 GB |
| Economy (544) | 544 | `distilled` (8 steps) | 256 px / 32-frame tiles |
| Quality (768) | 768 | `distilled` (8 steps) | 512 px / 128-frame tiles on GPUs above 8 GB; automatic small tiles on smaller GPUs |
| Best (768 Dev) | 768 | `dev` (15 steps) | 512 px / 128-frame tiles on GPUs above 8 GB; automatic small tiles on smaller GPUs |

The presets ignore the disabled Advanced controls without changing their saved values. Switching back to Manual restores their use. Existing nodes saved with 1.x scripts keep their indices (0–2) and stay backwards-compatible when opened.

See the [72-frame comparison and measurements](docs/quality-profiles.md) for the original 544 vs 768 distilled comparison. Leave other ComfyUI generations idle; if memory runs out, use Economy or Manual at 544.

### Picking people from a person map

**Analyze people** finds everyone in the shot using SAM 3.1 and tracks each person through the range into a numbered map. After that, selecting is instant, with no SAM run:

- Drag a point onto a person and they are kept; each person can have their own point, and every kept person stays a separate ID.
- Tick **exclude** on a point to take that person out. With only exclude points the result is *everyone but them*; with include points it is what you included minus what you excluded.
- Points off the map are ordinary SAM prompts.
- If every point ends up excluded, Compute stops with a message instead of silently falling back to automatic selection.

Re-analyze after changing the plate, range or version.

## How it was built

The node is three small pieces:

1. **The model, through ComfyUI's HTTP API.** `AlphaGen/alphagen/workflow_api.json` is the video-only active path of the LTX-2.5 V2V workflow (no Audio VAE, no audio encode/decode): Alpha Gen adapter at strength 1.0, empty prompts, no image conditioning, no prompt enhancer and no paid API branch. Four weight files (~39 GB) are needed for Distilled, plus an optional Dev transformer for 15-step inference. The plate is resized without stretching, padded to 32-pixel dimensions and staged in ComfyUI's input folder, which is why the server must be local. When ComfyUI provides `SaveImageAdvanced` and `ModelAttentionBackend`, Alpha Gen automatically writes 16-bit float linear EXR mattes and uses `comfy kitchen attention`.
2. **Long shots in chunks.** In `overlap` mode (default), ranges longer than 121 frames are split into 121-frame chunks with at least 16 shared frames blended linearly (no optical flow, no invented frames). In `pinned` mode, 81-frame chunks pin frame 0 to the previous chunk's last matte frame via `LTXVImgToVideoInplace`. VAE decode streams to disk, and seams are kept in float16 to bound memory.
3. **Subject selection via ComfyUI's SAM 3.1.** Points and person analysis run in a subprocess using ComfyUI's Python and native SAM 3.1 (`detect_interval=4` in click mode). The tracked mask is dilated and softened and crops the Alpha Gen matte; when **focus on subject** is enabled, LTX runs on the expanded subject bounding box. Idle ComfyUI models are unloaded only when free VRAM falls below threshold.

The Nuke side is a Python plugin built on a small shared helper, `aitools`, that runs the engine as a background job with progress and cancellation and writes the matte to a 3-layer EXR cache (`.alphagen-ltx-raw/`, `.alphagen-sam-clicks/`, and final composited EXRs with optional `fg` channels).

## Measured limits

- **2.0.0 RTX 3090 E2E measurement (Windows, ComfyUI v0.48.2 `d17e3b67` + `ComfyUI-LTXVideo` `ced6bad`, 25 frames of `TOS_070_0010` 1280×675 linear EXR, `SaveImageAdvanced` 16-bit linear EXR + `comfy kitchen attention`):**
  - Distilled 544 (cold ~39 GB model load): **182.8 s**, peak VRAM **21,152 MiB**.
  - Toggling `clean_edges` on the same range (3-layer cache hit, CPU only): **8.0 s** (0 GPU calls).
  - Best (768 Dev, 15 steps, warm models, 1280×672 effective): **122.1 s**, peak VRAM **21,588 MiB** (no `low_vram` fallback needed).
- 144-frame forward/reverse smoke test at 544 px with Subject points and overlap (1.x constrained-VRAM simulation): 364 s on a 24 GB RTX 3090 with other processes holding memory (~7.7 GiB effective budget; sampled peaks 7,774 MiB ComfyUI and 1,352 MiB SAM). **This is not a test on a physical 8 GB GPU.**
- Small decode tiles against the original cache on a 72-frame test: mean MAE 0.0059, 2.8% of pixels differing by more than 0.05. Contours, hair and props change; do not assume equal quality.
- Touching subjects can still merge in SAM tracking. Use **Preview selection**.
- Not verified: a physical 8 GB GPU, clean from-scratch 39 GB weight downloads on Windows/Linux, or Nuke 17.1 GUI interactive `CopyFG` behaviour before the first Compute.
- Nuke 17.1 crashed (SIGSEGV in the native OpenEXR reader) when Python `node.sample()` ran while the Viewer was rendering the EXRs. Avoid scripted sampling of a live Viewer.
- Do not start other ComfyUI generations during Compute; the queue check is not an atomic reservation.
- Full-HD (1920×1088) inference is documented for H100/B200-class GPUs.

## Tests

```bash
cd AlphaGen
PYTHONPATH=../aitools python -m pytest -q tests
```

## Licenses

- This repository's own code: Apache-2.0, see [LICENSE](LICENSE).
- The LTX-2.5 model and the Alpha Gen adapter are under the [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x). They are not distributed here; you accept the terms with Lightricks when downloading. Commercial use by an entity with annual revenue of US$10 million or more requires a paid license from Lightricks.
- Optional SAM 3.1 weights (`sam3.1_multiplex_fp16.safetensors`, downloaded on demand by `medratools sam`) are under Meta's SAM License. No weights are included.
