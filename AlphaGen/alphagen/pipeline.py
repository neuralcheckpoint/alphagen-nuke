"""LTX-2.5 Alpha Gen orchestration and matte-cache output."""

import glob
import json
import math
import os
import re
import shutil
import time
import uuid
from fractions import Fraction
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import av
import numpy as np
import OpenImageIO as oiio
import torch
from PIL import Image, ImageFilter
import websocket

from aitools_engine import imageio
from aitools_engine.events import emit, read_manifest
from aitools_engine.i18n import tr
from . import edges, subject

CACHE_VERSION = 7  # 7: decoupled LTX raw / SAM clicks / final caches, dev variant, pinned seams, ROI, clean edges
MODEL = "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors"
MAX_WIDTH = 1920
MAX_HEIGHT = 1088
CHUNK_FRAMES = 121
OVERLAP_FRAMES = 16
PINNED_CHUNK_FRAMES = 81
RESOLUTIONS = (544, 768, 1088)
MODEL_VARIANTS = ("distilled", "dev")
SEAM_MODES = ("overlap", "pinned")
EMPTY_COND_FILE = "alphagen_empty_cond_ltx25.safetensors"
RAW_LAYER = "raw.alpha"
SOFTWARE = "Alpha Gen (LTX-2.5)"
SUBJECT_REACH = 0.03  # fringe kept around the picked parts, as a fraction of image height
SUBJECT_BLUR_PX = 1.5
_LAYER = re.compile(r"\A[A-Za-z0-9_.]+\Z")
# Nodes of workflow_api.json whose websocket events drive the progress bar.
SAMPLER = "5516:4829"
DECODER = "5518:5538"

_UNET_CANDIDATES = {
    "distilled": (
        "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "ltx-2.5-22b-distilled-transformer-comfy-nvfp4.safetensors",
        "ltx-2.5-22b-distilled-transformer-comfy-bf16.safetensors",
        "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    ),
    "dev": (
        "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors",
        "ltx-2.5-22b-dev-transformer-comfy-bf16.safetensors",
        "ltx-2.5-22b-dev-transformer-bf16.safetensors",
    ),
}
_VAE_CANDIDATES = (
    "ltx-2.5-video-vae-bf16.safetensors",
    "ltx-2.5-video-vae-conv-bf16.safetensors",
)
_DEFAULT_UNET = _UNET_CANDIDATES["distilled"][0]
_DEFAULT_VAE = _VAE_CANDIDATES[0]


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _settings():
    """``medratools.json`` written by the Medratools installer beside the tool folder."""
    path = os.path.join(os.path.dirname(project_root()), "medratools.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}


def comfy_root():
    path = os.environ.get("COMFYUI_ROOT") or _settings().get("comfyui_root")
    if not path:
        path = os.path.join(project_root(), "../../../../ComfyUI")
    return os.path.abspath(os.path.expanduser(path))


def workflow_path():
    override = os.environ.get("ALPHAGEN_WORKFLOW")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflow_api.json")


# API-format loaders and the ComfyUI model folder each one reads from.
_LOADERS = {
    "UNETLoader": ("unet_name", "diffusion_models"),
    "CLIPLoader": ("clip_name", "text_encoders"),
    "VAELoader": ("vae_name", "vae"),
    "LTXICLoRALoaderModelOnly": ("lora_name", "loras"),
    "LTXVLoadConditioning": ("file_name", "embeddings"),
}


def _model_dirs(root, folder):
    """Where ComfyUI looks for ``folder``: its own models/, then extra_model_paths.yaml."""
    dirs = [os.path.join(root, "models", folder)]
    try:
        with open(os.path.join(root, "extra_model_paths.yaml"), "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except FileNotFoundError:
        return dirs
    # shortcut: reads only the "key: value" / "key: |" layout of ComfyUI's example file (this venv
    # has no PyYAML); switch to yaml.safe_load if a config uses anchors or inline lists.
    sections, key, key_indent = [], None, None
    for line in lines:
        text = "" if line.lstrip().startswith("#") else line.split(" #")[0].rstrip()
        if not text:
            continue
        indent = len(text) - len(text.lstrip())
        if indent == 0:
            sections.append({"base": "", "dirs": []})
            key = key_indent = None
        elif sections:
            if key_indent is None or indent <= key_indent:
                key_indent = indent
                key, _, value = text.strip().partition(":")
                value = value.strip().strip("'\"|")
            else:
                value = text.strip()  # a line of the "key: |" block
            if key == "base_path":
                sections[-1]["base"] = value
            elif key == folder and value:
                sections[-1]["dirs"].append(value)
    for section in sections:
        # A relative base_path is relative to the yaml, as in ComfyUI.
        dirs += [os.path.normpath(os.path.join(root, section["base"], path)) for path in section["dirs"]]
    return dirs


def _resolve_model_file(root, folder, preferred, candidates=()):
    """Return ``(filename, full_path)`` for the first existing file among preferred + candidates."""
    dirs = _model_dirs(root, folder)
    ordered = [preferred] + [name for name in candidates if name != preferred]
    for name in ordered:
        for directory in dirs:
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate):
                return name, candidate
    return preferred, os.path.join(dirs[0], preferred)


def _find_empty_cond(root):
    for directory in _model_dirs(root, "embeddings"):
        candidate = os.path.join(directory, EMPTY_COND_FILE)
        if os.path.isfile(candidate):
            return candidate
    return None


def _model_paths(root, workflow, *, model_variant="distilled", use_empty_cond=False):
    paths = set()
    for node in workflow.values():
        class_type = node.get("class_type")
        if use_empty_cond and class_type == "CLIPLoader":
            continue
        loader = _LOADERS.get(class_type)
        if not loader:
            continue
        name = node["inputs"][loader[0]]
        if class_type == "UNETLoader" and (name == _DEFAULT_UNET or model_variant == "dev"):
            candidates = _UNET_CANDIDATES.get(model_variant, _UNET_CANDIDATES["distilled"])
            preferred = candidates[0] if model_variant == "dev" else name
            _, full_path = _resolve_model_file(root, loader[1], preferred, candidates)
            paths.add(full_path)
        elif class_type == "VAELoader" and name in _VAE_CANDIDATES:
            _, full_path = _resolve_model_file(root, loader[1], name, _VAE_CANDIDATES)
            paths.add(full_path)
        else:
            _, full_path = _resolve_model_file(root, loader[1], name)
            paths.add(full_path)
    if use_empty_cond:
        _, full_path = _resolve_model_file(root, "embeddings", EMPTY_COND_FILE)
        paths.add(full_path)
    return sorted(paths)


def _file_stamp(path):
    try:
        info = os.stat(path)
    except OSError:
        return None
    return [info.st_size, info.st_mtime_ns]


def _input(workflow, node_id, class_type, name):
    node = workflow.get(node_id)
    if not node or node.get("class_type") != class_type or name not in node.get("inputs", {}):
        raise ValueError("The Alpha Gen workflow changed: expected {} {} with input {}".format(
            class_type, node_id, name
        ))
    return node["inputs"]


def prepare_workflow(workflow, source, output_prefix, resolution, seed, low_vram=False, *,
                     exr_output=False, model_variant="distilled", attention_backend=None,
                     empty_cond=None, pin_image=None, comfy_root_path=None):
    """Fill the bundled API graph for one clip; the adapter and empty prompts are fixed in it."""
    if model_variant not in MODEL_VARIANTS:
        raise ValueError("model_variant must be one of {}".format(", ".join(MODEL_VARIANTS)))

    _input(workflow, "5001", "LoadVideo", "file")["file"] = source
    save_node = workflow.get("4852")
    if not save_node or save_node.get("class_type") not in ("SaveImage", "SaveImageAdvanced", "SaveVideo"):
        raise ValueError("The Alpha Gen workflow changed: expected SaveImage/SaveVideo 4852")
    if exr_output:
        workflow["4852"] = {
            "class_type": "SaveImageAdvanced",
            "inputs": {
                "images": [DECODER, 0],
                "filename_prefix": output_prefix,
                "format": "exr",
                "format.bit_depth": "16-bit float",
                "format.input_color_space": "linear",
            },
        }
    else:
        workflow["4852"] = {
            "class_type": "SaveImage",
            "inputs": {"images": [DECODER, 0], "filename_prefix": output_prefix},
        }

    _input(workflow, "5548:5026", "ResizeImageMaskNode", "resize_type.shorter_size")[
        "resize_type.shorter_size"] = int(resolution)
    _input(workflow, "5516:4832", "RandomNoise", "noise_seed")["noise_seed"] = int(seed)

    if low_vram:
        decoder = _input(workflow, DECODER, "VAEDecodeTiled", "tile_size")
        decoder.update(tile_size=256, temporal_size=32, temporal_overlap=8)

    lora = _input(workflow, "5004:5606", "LTXICLoRALoaderModelOnly", "lora_name")
    if lora["lora_name"] != MODEL or lora["strength_model"] != 1.0:
        raise ValueError("The Alpha Gen workflow must load {} at strength 1.0".format(MODEL))

    unet = _input(workflow, "5004:5602", "UNETLoader", "unet_name")
    vae = _input(workflow, "5004:5601", "VAELoader", "vae_name")
    if model_variant == "dev":
        preferred_unet = _UNET_CANDIDATES["dev"][0]
    else:
        preferred_unet = unet["unet_name"]
    if comfy_root_path:
        unet["unet_name"], _ = _resolve_model_file(
            comfy_root_path, "diffusion_models", preferred_unet, _UNET_CANDIDATES[model_variant]
        )
        if vae["vae_name"] in _VAE_CANDIDATES:
            vae["vae_name"], _ = _resolve_model_file(
                comfy_root_path, "vae", vae["vae_name"], _VAE_CANDIDATES
            )
    else:
        unet["unet_name"] = preferred_unet

    model_ref = ["5004:5606", 0]
    if attention_backend:
        workflow["5004:5607"] = {
            "class_type": "ModelAttentionBackend",
            "inputs": {"model": model_ref, "attention": attention_backend},
        }
        model_ref = ["5004:5607", 0]

    guider = _input(workflow, "5516:4828", "CFGGuider", "model")
    if model_variant == "dev":
        workflow["5516:9101"] = {
            "class_type": "ModelSamplingLTXV",
            "inputs": {"model": model_ref, "max_shift": 2.05, "base_shift": 0.95},
        }
        workflow["5516:9102"] = {
            "class_type": "RescaleCFG",
            "inputs": {"model": ["5516:9101", 0], "multiplier": 0.7},
        }
        guider["model"] = ["5516:9102", 0]
        guider["cfg"] = 1.0
        _input(workflow, "5516:4831", "KSamplerSelect", "sampler_name")["sampler_name"] = "euler"
        workflow["5516:4984"] = {
            "class_type": "LTXVScheduler",
            "inputs": {
                "steps": 15,
                "max_shift": 2.05,
                "base_shift": 0.95,
                "stretch": True,
                "terminal": 0.1,
            },
        }
    else:
        guider["model"] = model_ref

    if empty_cond:
        for node_id in ("5004:5605", "5014:2483", "5014:2612"):
            workflow.pop(node_id, None)
        workflow["5014:2480"] = {
            "class_type": "LTXVLoadConditioning",
            "inputs": {"file_name": empty_cond, "device": "cpu"},
        }
        cond = _input(workflow, "5014:1241", "LTXVConditioning", "positive")
        cond["positive"] = ["5014:2480", 0]
        cond["negative"] = ["5014:2480", 0]

    if pin_image:
        workflow["9002:9201"] = {
            "class_type": "LoadImage",
            "inputs": {"image": pin_image},
        }
        workflow["9002:9202"] = {
            "class_type": "LTXVPreprocess",
            "inputs": {"image": ["9002:9201", 0], "img_compression": 18},
        }
        workflow["9002:9203"] = {
            "class_type": "LTXVImgToVideoInplace",
            "inputs": {
                "vae": ["5004:5601", 0],
                "image": ["9002:9202", 0],
                "latent": ["9002:5012", 2],
                "strength": 1.0,
                "bypass": False,
            },
        }
        _input(workflow, SAMPLER, "SamplerCustomAdvanced", "latent_image")["latent_image"] = ["9002:9203", 0]

    return workflow


def layout(width, height, requested_resolution):
    """Fit the plate without stretching; pad to 32-pixel dimensions."""
    width, height = int(width), int(height)
    requested_resolution = int(requested_resolution)
    if width < 1 or height < 1:
        raise ValueError("Source dimensions must be positive")
    if requested_resolution not in RESOLUTIONS:
        raise ValueError("Resolution must be one of {}".format(", ".join(map(str, RESOLUTIONS))))

    if width >= height:
        max_short = min(MAX_HEIGHT, MAX_WIDTH * height / width)
    else:
        max_short = min(MAX_WIDTH, MAX_HEIGHT * width / height)
    short = min(requested_resolution, min(width, height), max_short)
    short = max(32, int(short // 32) * 32)
    scale = min(1.0, short / min(width, height))
    content_width = max(1, int(round(width * scale)))
    content_height = max(1, int(round(height * scale)))
    canvas_width = int(math.ceil(content_width / 32.0) * 32)
    canvas_height = int(math.ceil(content_height / 32.0) * 32)
    if canvas_width > MAX_WIDTH or canvas_height > MAX_HEIGHT:
        raise ValueError("The source aspect ratio exceeds Alpha Gen's 1920x1088 limit")
    return {
        "width": canvas_width,
        "height": canvas_height,
        "content_width": content_width,
        "content_height": content_height,
        "left": (canvas_width - content_width) // 2,
        "top": (canvas_height - content_height) // 2,
        "shorter_size": min(canvas_width, canvas_height),
    }


def plan_chunks(first, last, seam_mode="overlap"):
    """Plan temporal chunks: 'overlap' (121f, >=16f overlap) or 'pinned' (81f, 1f overlap)."""
    first, last = int(first), int(last)
    if last < first:
        raise ValueError("Last frame is before first frame")
    if seam_mode not in SEAM_MODES:
        raise ValueError("seam_mode must be one of {}".format(", ".join(SEAM_MODES)))

    if seam_mode == "pinned":
        limit = PINNED_CHUNK_FRAMES
        if last - first + 1 <= limit:
            ranges = [(first, last)]
        else:
            ranges = []
            start = first
            while True:
                end = min(start + limit - 1, last)
                ranges.append((start, end))
                if end >= last:
                    break
                start = end  # 1-frame overlap: last frame of chunk N pins frame 0 of chunk N+1
    else:
        limit = CHUNK_FRAMES
        if last - first + 1 <= CHUNK_FRAMES:
            ranges = [(first, last)]
        else:
            ranges = [(first, first + CHUNK_FRAMES - 1)]
            while ranges[-1][1] < last:
                start = min(ranges[-1][0] + CHUNK_FRAMES - OVERLAP_FRAMES,
                            last - CHUNK_FRAMES + 1)
                ranges.append((start, start + CHUNK_FRAMES - 1))

    result = []
    for start, end in ranges:
        count = end - start + 1
        padded = max(9, int(math.ceil((count - 1) / 8.0) * 8 + 1))
        if padded > limit:
            raise AssertionError("chunk padding exceeded the Alpha Gen limit")
        result.append({"first": start, "last": end, "count": count, "padded": padded})
    return result


def _blend_weight(frame, first, last):
    """Return the later clip's linear weight over one inclusive overlap."""
    if first == last:
        return 0.5
    return (frame - first) / float(last - first)


def _compute_roi_box(width, height, masks):
    """Union bbox of mask > 0.5 across frames, expanded by 25% per axis (min 64 px), even-aligned.

    Returns ``[x0, y0, x1, y1]``, ``None`` if the ROI covers >= 85% of the plate,
    or ``[]`` if the selection is empty on every frame.
    """
    x0, y0, x1, y1 = width, height, 0, 0
    found = False
    for mask in masks:
        ys, xs = np.nonzero(mask > 0.5)
        if ys.size:
            found = True
            y0 = min(y0, int(ys.min()))
            y1 = max(y1, int(ys.max()) + 1)
            x0 = min(x0, int(xs.min()))
            x1 = max(x1, int(xs.max()) + 1)
    if not found:
        return []
    pad_x = max(64, int(round(0.25 * (x1 - x0))))
    pad_y = max(64, int(round(0.25 * (y1 - y0))))
    x0 = max(0, x0 - pad_x) & ~1
    y0 = max(0, y0 - pad_y) & ~1
    x1 = min(width, (x1 + pad_x + 1) & ~1)
    y1 = min(height, (y1 + pad_y + 1) & ~1)
    if x1 <= x0:
        x1 = min(width, x0 + 2)
    if y1 <= y0:
        y1 = min(height, y0 + 2)
    if (x1 - x0) * (y1 - y0) >= 0.85 * width * height:
        return None
    return [x0, y0, x1, y1]


def _fit_rgb(frame, target, roi_box=None):
    rgb_src = frame.rgb
    if roi_box is not None:
        x0, y0, x1, y1 = roi_box
        rgb_src = rgb_src[y0:y1, x0:x1]
    rgb = imageio.to_display(torch.from_numpy(np.ascontiguousarray(rgb_src)), frame.is_float).clamp(0.0, 1.0).numpy()
    pixels = np.asarray(np.rint(rgb * 255.0), dtype=np.uint8)
    content = Image.fromarray(pixels, "RGB")
    if content.size != (target["content_width"], target["content_height"]):
        content = content.resize(
            (target["content_width"], target["content_height"]), Image.Resampling.LANCZOS
        )
    canvas = Image.new("RGB", (target["width"], target["height"]), (0, 0, 0))
    canvas.paste(content, (target["left"], target["top"]))
    return np.asarray(canvas, dtype=np.uint8)


def _write_input_video(input_pattern, chunk, target, path, fps, roi_box=None):
    rate = Fraction(str(fps)).limit_denominator(1001)
    time_base = Fraction(rate.denominator, rate.numerator)
    output = av.open(path, mode="w")
    video = output.add_stream("libx264", rate=rate)
    video.width = target["width"]
    video.height = target["height"]
    video.pix_fmt = "yuv444p"
    video.options = {"crf": "8", "preset": "veryfast"}
    try:
        for offset in range(chunk["padded"]):
            frame_number = min(chunk["first"] + offset, chunk["last"])
            plate = imageio.read_frame(imageio.frame_path(input_pattern, frame_number))
            if (plate.width, plate.height) != (target["source_width"], target["source_height"]):
                raise ValueError("Source display dimensions changed at frame {}".format(frame_number))
            pixels = _fit_rgb(plate, target, roi_box=roi_box)
            picture = av.VideoFrame.from_ndarray(pixels, format="rgb24").reformat(format="yuv444p")
            picture.pts = offset
            picture.time_base = time_base
            for packet in video.encode(picture):
                output.mux(packet)
        for packet in video.encode():
            output.mux(packet)
    finally:
        output.close()


def _read_exr_matte(path):
    image = oiio.ImageInput.open(path)
    if image is None:
        raise IOError("Cannot open {}: {}".format(path, oiio.geterror()))
    try:
        spec = image.spec()
        count = min(spec.nchannels, 3)
        pixels = image.read_image(0, 0, 0, count, oiio.FLOAT)
        if pixels is None:
            raise IOError("Cannot read {}: {}".format(path, image.geterror()))
    finally:
        image.close()
    arr = np.asarray(pixels, dtype=np.float32).reshape(spec.height, spec.width, count)
    if count >= 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        gray = arr[..., 0]
    return np.clip(gray, 0.0, 1.0).astype(np.float32)


def _read_matte(paths, expected_frames):
    """Yield EXR (float32) or PNG (uint8) frames as grayscale without retaining a whole clip in RAM."""
    count = 0
    for path in paths:
        if count >= expected_frames:
            raise ValueError("Alpha Gen returned more than {} frames".format(expected_frames))
        count += 1
        if str(path).lower().endswith(".exr"):
            yield _read_exr_matte(path)
        else:
            with Image.open(path) as image:
                yield np.asarray(image.convert("L"))
    if count != expected_frames:
        raise ValueError(
            "Alpha Gen returned {} frames; expected {}".format(count, expected_frames)
        )


def _restore_matte(pixels, target, width, height, roi_box=None):
    arr = np.asarray(pixels)
    is_float = np.issubdtype(arr.dtype, np.floating)
    if is_float:
        matte = Image.fromarray(arr.astype(np.float32), "F")
    else:
        matte = Image.fromarray(arr.astype(np.uint8), "L")
    if matte.size != (target["width"], target["height"]):
        matte = matte.resize((target["width"], target["height"]), Image.Resampling.LANCZOS)
    x, y = target["left"], target["top"]
    matte = matte.crop((x, y, x + target["content_width"], y + target["content_height"]))

    dst_w = (roi_box[2] - roi_box[0]) if roi_box is not None else width
    dst_h = (roi_box[3] - roi_box[1]) if roi_box is not None else height
    if matte.size != (dst_w, dst_h):
        matte = matte.resize((dst_w, dst_h), Image.Resampling.LANCZOS)
    result = np.asarray(matte, dtype=np.float32)
    if not is_float:
        result = result / 255.0
    result = np.clip(result, 0.0, 1.0)
    if roi_box is not None:
        canvas = np.zeros((height, width), dtype=np.float32)
        x0, y0, x1, y1 = roi_box
        canvas[y0:y1, x0:x1] = result
        return canvas
    return result


def _save_pin_image(matte_pixels, path):
    arr = np.asarray(matte_pixels)
    if np.issubdtype(arr.dtype, np.floating):
        gray = np.asarray(np.rint(np.clip(arr, 0.0, 1.0) * 255.0), dtype=np.uint8)
    else:
        gray = arr.astype(np.uint8)
    Image.fromarray(gray, "L").convert("RGB").save(path)


def _runtime():
    root = comfy_root()
    host = os.environ.get("COMFY_HOST", "127.0.0.1")
    port = int(os.environ.get("COMFY_PORT") or _settings().get("port") or 8188)
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(tr("Alpha Gen requires a local ComfyUI server because its clips use ComfyUI's input folder"))
    if not 1 <= port <= 65535:
        raise RuntimeError(tr("COMFY_PORT must be between 1 and 65535"))
    return {
        "root": root,
        "host": host,
        "port": port,
        "workflow": workflow_path(),
    }


def _address(config):
    host = config["host"]
    return "{}:{}".format("[{}]".format(host) if ":" in host else host, config["port"])


def _request(config, path, payload=None, timeout=30):
    url = "http://{}{}".format(_address(config), path)
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _object_info(config, class_type):
    try:
        return _request(config, "/object_info/" + class_type, timeout=10)
    except Exception:
        return {}


def _has_kitchen_attention(info):
    node = info.get("ModelAttentionBackend") if isinstance(info, dict) else None
    if not isinstance(node, dict):
        return False
    required = (node.get("input") or {}).get("required") or {}
    att = required.get("attention")
    if isinstance(att, list) and att:
        options = att[0]
        if isinstance(options, list):
            return "comfy kitchen attention" in options
        if len(att) > 1 and isinstance(att[1], dict):
            opts = att[1].get("options")
            if isinstance(opts, list):
                return "comfy kitchen attention" in opts
    return False


def _comfy_queue_idle(config):
    queue = _request(config, "/queue", timeout=5)
    running = queue.get("queue_running")
    pending = queue.get("queue_pending")
    if not isinstance(running, list) or not isinstance(pending, list):
        raise RuntimeError(tr("ComfyUI returned an invalid queue status; refusing to start SAM 3.1"))
    return not running and not pending


def _require_comfy_idle(config):
    if not _comfy_queue_idle(config):
        raise RuntimeError(tr("ComfyUI became busy; Alpha Gen stopped before starting another GPU stage"))


def _free_comfy_models(config, min_free_gib=6.0):
    """Unload idle ComfyUI models only when free VRAM is below ``min_free_gib``."""
    _require_comfy_idle(config)
    try:
        stats = _request(config, "/system_stats", timeout=5)
        free_bytes = int(stats["devices"][0]["vram_free"])
        if free_bytes >= min_free_gib * (1024 ** 3):
            return
    except Exception:
        pass
    url = "http://{}{}".format(_address(config), "/free")
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    request = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        response.read()
    _require_comfy_idle(config)


def _work_dir(parent, prefix):
    """A fresh folder in the cache folder that inherits its permissions. tempfile.mkdtemp
    gives an owner-only ACL on Windows (Python 3.12.4+), and on a drive whose files belong
    to another account (a disk from before a reinstall) not even the user can open it."""
    while True:
        path = os.path.join(parent, prefix + uuid.uuid4().hex[:8])
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            continue


def _cut_to_subject(matte, mask, others=None):
    """Keep the parts of the Alpha Gen matte that belong to the picked subjects.

    SAM's mask only decides ownership; the matte keeps its own edges. A solid part
    of the matte (alpha > 0.5) touching the picked mask is kept whole (a held prop,
    a motion-blurred arm SAM missed), and its fringe within SUBJECT_REACH of the
    image height is kept too (hair). ``others``: masks of people not picked; a part
    that also touches them is cut to the pick's own mask and fringe, and fringe
    pixels go to whoever is nearest. This can remove, not recover, subjects.
    """
    from scipy import ndimage

    if mask.shape != matte.shape or (others is not None and others.shape != matte.shape):
        raise ValueError("SAM subject mask dimensions do not match the Alpha Gen matte")
    picked = mask > 0.5
    if not picked.any():
        return np.zeros_like(matte)
    people = picked if others is None else picked | (others > 0.5)
    _distance, (rows, columns) = ndimage.distance_transform_edt(~people, return_indices=True)
    nearest_picked = picked[rows, columns]
    parts, _count = ndimage.label(matte > 0.5)
    # Only parts that touch the pick alone are its (a held prop). Splitting a part shared with
    # someone else by nearest person cuts wedges that jump from frame to frame.
    shared = np.unique(parts[people & ~picked])
    touching = np.setdiff1d(np.unique(parts[picked]), shared)
    body = picked | np.isin(parts, touching[touching > 0])
    reach = SUBJECT_REACH * matte.shape[0]
    keep = (ndimage.distance_transform_edt(~body) <= reach) & nearest_picked
    pixels = np.asarray(keep, dtype=np.uint8) * 255
    soft = Image.fromarray(pixels, "L").filter(ImageFilter.GaussianBlur(SUBJECT_BLUR_PX))
    return matte * (np.asarray(soft, dtype=np.float32) / 255.0)


def _check_server(config, *, model_variant="distilled", seam_mode="overlap"):
    if not os.path.isfile(config["workflow"]):
        raise RuntimeError(tr("Alpha Gen workflow not found: {}", config["workflow"]))
    with open(config["workflow"], "r", encoding="utf-8") as handle:
        workflow = json.load(handle)
    try:
        stats = _request(config, "/system_stats", timeout=5)
    except Exception as exc:
        raise RuntimeError(tr("ComfyUI is not reachable on port {} (start the Medratools backend): {}", config["port"], exc))

    has_exr = bool(_object_info(config, "SaveImageAdvanced"))
    att_info = _object_info(config, "ModelAttentionBackend")
    attention_backend = "comfy kitchen attention" if _has_kitchen_attention(att_info) else None
    has_load_cond = bool(_object_info(config, "LTXVLoadConditioning"))
    empty_cond = EMPTY_COND_FILE if (has_load_cond and _find_empty_cond(config["root"])) else None

    missing = [
        path for path in _model_paths(
            config["root"], workflow, model_variant=model_variant, use_empty_cond=bool(empty_cond)
        )
        if not os.path.isfile(path)
    ]
    if missing:
        raise RuntimeError(tr("Model files are missing (run the Medratools model download):\n{}", "\n".join(missing)))

    required_nodes = {node["class_type"] for node in workflow.values()}
    if empty_cond:
        required_nodes -= {"CLIPLoader", "CLIPTextEncode"}
        required_nodes.add("LTXVLoadConditioning")
    if model_variant == "dev":
        required_nodes.update({"ModelSamplingLTXV", "RescaleCFG", "LTXVScheduler"})
    if seam_mode == "pinned":
        required_nodes.update({"LoadImage", "LTXVPreprocess", "LTXVImgToVideoInplace"})

    absent = sorted(
        class_type for class_type in required_nodes
        if not _object_info(config, class_type)
    )
    if absent:
        raise RuntimeError(tr("ComfyUI is missing nodes (ComfyUI-LTXVideo or an older ComfyUI?): {}", ", ".join(absent)))

    stats["_capabilities"] = {
        "exr_output": has_exr,
        "attention_backend": attention_backend,
        "empty_cond": empty_cond,
    }
    return stats


def _small_decode(stats, forced=False):
    if forced:
        return True
    try:
        total = int(stats["devices"][0]["vram_total"])
        if total <= 0:
            raise ValueError("non-positive VRAM")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("ComfyUI did not report valid device memory") from exc
    # Free VRAM excludes reusable loaded models; it is not the device budget.
    return total <= 8 * 1024 ** 3


def check_runtime():
    """Validate the workflow, model files, server and node types; never queues GPU work."""
    config = _runtime()
    stats = _check_server(config)
    caps = stats.get("_capabilities") or {}
    with open(config["workflow"], "r", encoding="utf-8") as handle:
        prepare_workflow(
            json.load(handle), "alphagen/preflight/clip.mp4", "alphagen/preflight/test", 544, 1,
            exr_output=caps.get("exr_output", False),
            attention_backend=caps.get("attention_backend"),
            empty_cond=caps.get("empty_cond"),
            comfy_root_path=config["root"],
        )
    return config


def _rejection(body):
    try:
        payload = json.loads(body)
    except ValueError:
        return body[-2000:]
    error = payload.get("error") or {}
    lines = [" ".join(filter(None, [error.get("message"), error.get("details")]))]
    for node_id, node in (payload.get("node_errors") or {}).items():
        for item in node.get("errors", []):
            lines.append("{} {}: {} {}".format(
                node.get("class_type", ""), node_id, item.get("message", ""), item.get("details", "")
            ).strip())
    return "\n".join(line for line in lines if line)


def _failure(status):
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            return "{} {}: {}".format(data.get("node_type"), data.get("node_id"), data.get("exception_message", "").strip())
        if kind == "execution_interrupted":
            return "interrupted in ComfyUI"
    return status.get("status_str") or "workflow did not complete"


def _follow(message, prompt_id, graph, status):
    """Turn one ComfyUI websocket message about this prompt into ``status(text, fraction)``."""
    data = message.get("data") or {}
    if data.get("prompt_id") != prompt_id:
        return
    node = data.get("node")
    if message.get("type") == "executing" and node in graph:
        if "Loader" in graph[node]["class_type"]:
            status(tr("loading models (the first run reads ~40 GB)"), 0.0)
        elif node == DECODER:
            status(tr("decoding the matte"), 0.9)
    elif message.get("type") == "progress" and node == SAMPLER:
        status(tr("sampling step {}/{}", data["value"], data["max"]), 0.9 * data["value"] / max(data["max"], 1))


def _run_workflow(config, input_relative, output_prefix, resolution, seed, status, low_vram=False, *,
                  exr_output=False, model_variant="distilled", attention_backend=None,
                  empty_cond=None, pin_image=None):
    with open(config["workflow"], "r", encoding="utf-8") as handle:
        graph = prepare_workflow(
            json.load(handle), input_relative, output_prefix, resolution, seed, low_vram,
            exr_output=exr_output, model_variant=model_variant,
            attention_backend=attention_backend, empty_cond=empty_cond,
            pin_image=pin_image, comfy_root_path=config["root"],
        )
    client_id = uuid.uuid4().hex
    # Step progress only exists on the websocket; completion is still read from /history.
    socket = websocket.create_connection("ws://{}/ws?clientId={}".format(_address(config), client_id), timeout=1)
    try:
        try:
            prompt_id = _request(config, "/prompt", {"prompt": graph, "client_id": client_id})["prompt_id"]
        except HTTPError as exc:
            raise RuntimeError(tr("ComfyUI rejected the Alpha Gen workflow:\n{}", _rejection(exc.read().decode("utf-8", "replace"))))
        status(tr("waiting for ComfyUI"), 0.0)

        # No overall timeout: a cold start loads ~40 GB of weights before the first step.
        next_check = 0.0
        while True:
            try:
                message = socket.recv()
            except websocket.WebSocketTimeoutException:
                message = None
            except websocket.WebSocketConnectionClosedException:
                raise RuntimeError(tr("ComfyUI dropped the Alpha Gen job; was the backend restarted?"))
            if isinstance(message, str):
                _follow(json.loads(message), prompt_id, graph, status)
            if time.monotonic() < next_check:
                continue
            next_check = time.monotonic() + 1.0
            entry = _request(config, "/history/" + prompt_id).get(prompt_id)
            if entry is None:
                queue = _request(config, "/queue")
                queued = {item[1] for item in queue.get("queue_running", []) + queue.get("queue_pending", [])}
                if prompt_id not in queued and _request(config, "/history/" + prompt_id).get(prompt_id) is None:
                    raise RuntimeError(tr("ComfyUI dropped the Alpha Gen job; was the backend restarted?"))
                continue
            outcome = entry.get("status", {})
            if outcome.get("status_str") != "success" or not outcome.get("completed"):
                raise RuntimeError(tr("ComfyUI Alpha Gen failed: {}", _failure(outcome)))
            break
    finally:
        socket.close()

    output_dir = os.path.join(config["root"], "output", *output_prefix.split("/")[:-1])
    stem = os.path.join(glob.escape(output_dir), glob.escape(output_prefix.rsplit("/", 1)[-1]) + "_*")
    exts = (".exr", ".png") if exr_output else (".png", ".exr")
    frames = []
    for ext in exts:
        frames = sorted(glob.glob(stem + ext))
        if frames:
            break
    if not frames:
        raise RuntimeError(tr("ComfyUI completed without writing the Alpha Gen matte in {}", output_dir))
    return frames


def _write_manifest(path, params):
    temporary = path + ".partial"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(params, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def _cache_matches(cached, params, config, *, check_models=True):
    if not isinstance(cached, dict) or any(cached.get(key) != value for key, value in params.items()):
        return False
    if not check_models:
        return True
    try:
        with open(config["workflow"], "r", encoding="utf-8") as handle:
            workflow = json.load(handle)
    except (OSError, ValueError):
        return True
    model_variant = params.get("model_variant", "distilled")
    use_empty_cond = bool(cached.get("empty_cond"))
    model_paths = _model_paths(config["root"], workflow, model_variant=model_variant, use_empty_cond=use_empty_cond)
    if any(not os.path.isfile(path) for path in model_paths):
        return True
    return (
        cached.get("workflow") == config["workflow"]
        and cached.get("workflow_stamp") == _file_stamp(config["workflow"])
        and cached.get("model_stamps") == [[path, _file_stamp(path)] for path in model_paths]
    )


def _check_subject_frames(input_pattern, reference, subjects):
    for frame_number in sorted({point[0] for point in subjects}):
        point_frame = imageio.read_frame(imageio.frame_path(input_pattern, frame_number))
        if (point_frame.width, point_frame.height) != (reference.width, reference.height):
            raise ValueError("Source display dimensions changed at subject frame {}".format(frame_number))


def preview_subjects(input_pattern, first, last, output_pattern, subjects, *, progress=None, config=None):
    """Track the SAM selection alone (no Alpha Gen) so the user can check it before Compute."""
    first, last = int(first), int(last)
    if last < first:
        raise ValueError("Last frame is before first frame")
    if not imageio.has_frame_token(output_pattern):
        raise ValueError("Preview output must be an EXR frame pattern such as preview/subject.####.exr")
    reference = imageio.read_frame(imageio.frame_path(input_pattern, first))
    selected = subject.normalize_subjects(subjects, first, last, reference.width, reference.height)
    if not selected:
        raise ValueError("Add a subject point before previewing the selection")
    _check_subject_frames(input_pattern, reference, selected)
    subject.runtime(comfy_root())
    try:
        _free_comfy_models(config or _runtime(), min_free_gib=6.0)
    except OSError:
        pass  # ComfyUI is not running, so it holds no GPU memory; a busy queue still raises.
    os.makedirs(os.path.dirname(os.path.abspath(output_pattern)), exist_ok=True)
    emit(progress, "setup", width=reference.width, height=reference.height,
         size=0, chunks=1, first=first, last=last)
    emit(progress, "status", message=tr("tracking selected subjects with SAM 3.1"), percent=0)
    subject.run_tracker(input_pattern, first, last, output_pattern, selected, comfy_root=comfy_root())
    emit(progress, "progress", done=1, total=1, frame=last)
    return last - first + 1


def analyze_subjects(input_pattern, first, last, output_pattern, key, *, progress=None, config=None):
    """Track every person found on frame ``key`` into an ID map (subjects.id) the Nuke node picks from."""
    first, last, key = int(first), int(last), int(key)
    if last < first:
        raise ValueError("Last frame is before first frame")
    if not first <= key <= last:
        raise ValueError("Analysis frame {} is outside {}-{}".format(key, first, last))
    if not imageio.has_frame_token(output_pattern):
        raise ValueError("Analysis output must be an EXR frame pattern such as subjects/id.####.exr")
    subject.runtime(comfy_root())
    try:
        _free_comfy_models(config or _runtime(), min_free_gib=10.0)
    except OSError:
        pass  # ComfyUI is not running, so it holds no GPU memory; a busy queue still raises.
    directory = os.path.dirname(os.path.abspath(output_pattern))
    os.makedirs(directory, exist_ok=True)
    try:
        os.remove(os.path.join(directory, "analysis.json"))  # only a finished analysis may be picked from
    except FileNotFoundError:
        pass
    reference = imageio.read_frame(imageio.frame_path(input_pattern, first))
    emit(progress, "setup", width=reference.width, height=reference.height,
         size=0, chunks=1, first=first, last=last)
    emit(progress, "status", message=tr("finding and tracking people with SAM 3.1"), percent=0)
    subject.run_tracker(input_pattern, first, last, output_pattern, [], comfy_root=comfy_root(), analyze_key=key)
    emit(progress, "progress", done=1, total=1, frame=last)
    return last - first + 1


def _check_id_map(id_map, first, last):
    """Validate {"pattern", "ids"} from the node; returns its cache entry."""
    pattern, ids = id_map.get("pattern"), id_map.get("ids")
    if not pattern or not imageio.has_frame_token(pattern):
        raise ValueError("The person map must be an EXR frame pattern")
    if not ids or any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in ids):
        raise ValueError("Picked people must be positive integers")
    manifest = os.path.join(os.path.dirname(os.path.abspath(pattern)), "analysis.json")
    analysis = read_manifest(manifest)
    if not isinstance(analysis, dict) or analysis.get("first", first + 1) > first or analysis.get("last", last - 1) < last:
        raise ValueError(tr("The person map does not cover {}-{}; press Analyze people again", first, last))
    return {"ids": sorted(set(ids)), "analysis": _file_stamp(manifest)}


def _load_subject_masks(frame_number, sam_pattern, id_map, id_entry):
    mask = others = None
    if sam_pattern is not None:
        mask_path = imageio.frame_path(sam_pattern, frame_number)
        mask = imageio.read_alpha(mask_path, subject.SUBJECT_LAYER)
        others = imageio.read_alpha(mask_path, subject.OTHERS_LAYER)
    if id_entry:
        ids = np.rint(imageio.read_alpha(imageio.frame_path(id_map["pattern"], frame_number), subject.ID_LAYER))
        picked = np.isin(ids, id_entry["ids"]).astype(np.float32)
        mask = picked if mask is None else np.maximum(mask, picked)
        unpicked = ((ids > 0) & (mask <= 0.5)).astype(np.float32)
        others = unpicked if others is None else np.maximum(others, unpicked)
    if others is not None and mask is not None:
        others = others * (mask <= 0.5)
    return mask, others


def _write_final_frame(output_pattern, frame_number, plate, layer, matte, clean_edges):
    channels = {layer: matte}
    if clean_edges:
        fg = edges.clean_edge_colour(plate.rgb, matte, is_float=plate.is_float)
        channels["fg.red"] = fg[..., 0]
        channels["fg.green"] = fg[..., 1]
        channels["fg.blue"] = fg[..., 2]
    imageio.write_channels(imageio.frame_path(output_pattern, frame_number), plate, channels, SOFTWARE)


def _ensure_sam_cache(output_dir, input_pattern, input_stamp, first, last,
                      selected_subjects, id_entry, sam_dependencies, force, config, progress):
    """Return ``(mask_pattern, ran_sam)`` for Cache 2 (``.alphagen-sam-clicks``)."""
    if not selected_subjects:
        return None, False
    sam_dir = os.path.join(output_dir, ".alphagen-sam-clicks")
    os.makedirs(sam_dir, exist_ok=True)
    sam_manifest = os.path.join(sam_dir, "sam_clicks.json")
    mask_pattern = os.path.join(sam_dir, "subject.####.exr")
    source_frames = list(range(first, last + 1))
    sam_params = {
        "version": CACHE_VERSION,
        "input": input_pattern,
        "input_stamp": input_stamp,
        "first": first,
        "last": last,
        "subjects": selected_subjects,
        "detect": not id_entry,
        "sam_dependencies": sam_dependencies,
    }
    cached = read_manifest(sam_manifest)
    hit = (
        not force
        and _cache_matches(cached, sam_params, config, check_models=False)
        and all(os.path.isfile(imageio.frame_path(mask_pattern, f)) for f in source_frames)
    )
    if hit:
        return mask_pattern, False

    try:
        os.remove(sam_manifest)
    except FileNotFoundError:
        pass
    _free_comfy_models(config, min_free_gib=6.0)
    emit(progress, "status", message=tr("tracking selected subjects with SAM 3.1"), percent=0)
    subject.run_tracker(
        input_pattern,
        first,
        last,
        mask_pattern,
        selected_subjects,
        comfy_root=comfy_root(),
        on_poll=lambda: _require_comfy_idle(config),
        others=True,
        detect=not id_entry,
    )
    _write_manifest(sam_manifest, sam_params)
    return mask_pattern, True


def _ensure_ltx_raw_cache(output_dir, input_pattern, input_stamp, first, last, fps, resolution,
                          seed, low_vram, model_variant, seam_mode, roi_box, target, chunks,
                          force, config, ran_sam, progress):
    """Ensure Cache 1 (``.alphagen-ltx-raw``) holds all raw LTX mattes; returns ``(raw_pattern, meta)``."""
    raw_dir = os.path.join(output_dir, ".alphagen-ltx-raw")
    os.makedirs(raw_dir, exist_ok=True)
    raw_manifest = os.path.join(raw_dir, "ltx_raw.json")
    raw_pattern = os.path.join(raw_dir, "raw.####.exr")
    source_frames = list(range(first, last + 1))

    chunk_limit = PINNED_CHUNK_FRAMES if seam_mode == "pinned" else CHUNK_FRAMES
    overlap_val = 1 if seam_mode == "pinned" else OVERLAP_FRAMES
    raw_params = {
        "version": CACHE_VERSION,
        "model": MODEL,
        "model_variant": model_variant,
        "seam_mode": seam_mode,
        "input": input_pattern,
        "input_stamp": input_stamp,
        "first": first,
        "last": last,
        "fps": fps,
        "resolution": int(resolution),
        "processed_size": [target["width"], target["height"]],
        "roi_box": roi_box,
        "seed": int(seed),
        "low_vram": bool(low_vram),
        "chunk_frames": chunk_limit,
        "overlap_frames": overlap_val,
    }
    cached = read_manifest(raw_manifest)
    hit = (
        not force
        and _cache_matches(cached, raw_params, config)
        and all(os.path.isfile(imageio.frame_path(raw_pattern, f)) for f in source_frames)
    )
    if hit:
        meta = {
            "model_stamps": cached.get("model_stamps"),
            "workflow": cached.get("workflow"),
            "workflow_stamp": cached.get("workflow_stamp"),
            "decode_tiles": cached.get("decode_tiles"),
            "empty_cond": cached.get("empty_cond"),
        }
        return raw_pattern, meta

    try:
        os.remove(raw_manifest)
    except FileNotFoundError:
        pass

    stats = _check_server(config, model_variant=model_variant, seam_mode=seam_mode)
    caps = stats.get("_capabilities") or {}
    small_decode = _small_decode(stats, low_vram)
    if ran_sam:
        _require_comfy_idle(config)

    with open(config["workflow"], "r", encoding="utf-8") as handle:
        workflow = json.load(handle)
    empty_cond = caps.get("empty_cond")
    model_paths = _model_paths(
        config["root"], workflow, model_variant=model_variant, use_empty_cond=bool(empty_cond)
    )
    meta = {
        "model_stamps": [[path, _file_stamp(path)] for path in model_paths],
        "workflow": config["workflow"],
        "workflow_stamp": _file_stamp(config["workflow"]),
        "decode_tiles": [256, 64, 32, 8] if small_decode else [512, 64, 128, 32],
        "empty_cond": empty_cond,
    }
    raw_params.update(meta)

    job_id = uuid.uuid4().hex
    input_dir = os.path.join(config["root"], "input", "alphagen", job_id)
    output_job_dir = os.path.join(config["root"], "output", "alphagen", job_id)
    pending_dir = None
    os.makedirs(input_dir)
    try:
        pending_dir = _work_dir(raw_dir, ".alphagen-pending-")
        emit(progress, "setup", width=target["width"], height=target["height"],
             size=target["shorter_size"], chunks=len(chunks), first=first, last=last)
        last_chunk_last_pixels = None
        for index, chunk in enumerate(chunks, 1):
            clip_name = "clip_{:03d}.mp4".format(index)
            clip_path = os.path.join(input_dir, clip_name)
            _write_input_video(input_pattern, chunk, target, clip_path, fps, roi_box=roi_box)
            input_relative = "alphagen/{}/{}".format(job_id, clip_name)
            prefix = "alphagen/{}/clip_{:03d}".format(job_id, index)

            pin_relative = None
            if seam_mode == "pinned" and index > 1 and last_chunk_last_pixels is not None:
                pin_name = "pin_{:03d}.png".format(index)
                _save_pin_image(last_chunk_last_pixels, os.path.join(input_dir, pin_name))
                pin_relative = "alphagen/{}/{}".format(job_id, pin_name)

            def status(message, fraction, index=index):
                emit(progress, "status", message=tr("chunk {}/{}: {}", index, len(chunks), message),
                     percent=int(100 * (index - 1 + fraction) / len(chunks)))

            if ran_sam:
                _require_comfy_idle(config)

            wf_kwargs = {}
            if (caps.get("exr_output") or model_variant != "distilled"
                    or caps.get("attention_backend") or empty_cond or pin_relative):
                wf_kwargs = {
                    "exr_output": caps.get("exr_output", False),
                    "model_variant": model_variant,
                    "attention_backend": caps.get("attention_backend"),
                    "empty_cond": empty_cond,
                    "pin_image": pin_relative,
                }
            matte_frames = _run_workflow(
                config, input_relative, prefix, target["shorter_size"], seed, status, small_decode,
                **wf_kwargs
            )
            previous = chunks[index - 2] if index > 1 else None
            following = chunks[index] if index < len(chunks) else None
            overlap_first = chunk["first"] if previous is None else max(chunk["first"], previous["first"])
            overlap_last = chunk["last"] if previous is None else min(chunk["last"], previous["last"])
            for offset, matte_pixels in enumerate(_read_matte(matte_frames, chunk["padded"])):
                if offset >= chunk["count"]:
                    continue
                if offset == chunk["count"] - 1:
                    last_chunk_last_pixels = matte_pixels
                if seam_mode == "pinned" and index > 1 and offset == 0:
                    continue  # duplicate of previous chunk's last frame
                frame_number = chunk["first"] + offset
                plate = imageio.read_frame(imageio.frame_path(input_pattern, frame_number))
                matte = _restore_matte(matte_pixels, target, plate.width, plate.height, roi_box=roi_box)

                if seam_mode == "overlap":
                    if previous is not None and previous["first"] <= frame_number <= previous["last"]:
                        overlap_path = os.path.join(pending_dir, "frame-{}.npy".format(frame_number))
                        with open(overlap_path, "rb") as handle:
                            old_matte = np.load(handle).astype(np.float32)
                        weight = _blend_weight(frame_number, overlap_first, overlap_last)
                        matte = old_matte * (1.0 - weight) + matte * weight
                        os.remove(overlap_path)

                    if following is not None and following["first"] <= frame_number <= chunk["last"]:
                        overlap_path = os.path.join(pending_dir, "frame-{}.npy".format(frame_number))
                        with open(overlap_path, "wb") as handle:
                            np.save(handle, matte.astype(np.float16))
                        continue

                imageio.write_channels(
                    imageio.frame_path(raw_pattern, frame_number), plate, {RAW_LAYER: matte}, SOFTWARE
                )
            emit(progress, "progress", done=index, total=len(chunks), frame=chunk["last"])
        if os.listdir(pending_dir):
            raise RuntimeError("Alpha Gen finished with unblended overlap frames")
        _write_manifest(raw_manifest, raw_params)
        return raw_pattern, meta
    finally:
        shutil.rmtree(input_dir, ignore_errors=True)
        shutil.rmtree(output_job_dir, ignore_errors=True)
        if pending_dir is not None:
            shutil.rmtree(pending_dir, ignore_errors=True)


def run(input_pattern, first, last, output_pattern, *, fps=24.0, resolution=544,
        seed=1234, layer="alphagen.alpha", force=False, progress=None,
        config=None, subjects=None, low_vram=False, id_map=None,
        model_variant="distilled", seam_mode="overlap",
        focus_subject=False, clean_edges=False):
    """id_map: {"pattern": person map EXRs, "ids": [picked people]} from analyze_subjects;
    its people are kept together with whatever the SAM ``subjects`` select."""
    first, last = int(first), int(last)
    fps = float(fps)
    if last < first:
        raise ValueError("Last frame is before first frame")
    if not 1.0 <= fps <= 240.0:
        raise ValueError("Frame rate must be between 1 and 240")
    if not _LAYER.match(layer):
        raise ValueError("The output layer must contain only letters, digits, '_' and '.'")
    if not imageio.has_frame_token(output_pattern):
        raise ValueError("Output must be an EXR frame pattern such as cache/alpha.####.exr")
    if model_variant not in MODEL_VARIANTS:
        raise ValueError("model_variant must be one of {}".format(", ".join(MODEL_VARIANTS)))
    if seam_mode not in SEAM_MODES:
        raise ValueError("seam_mode must be one of {}".format(", ".join(SEAM_MODES)))

    config = config or _runtime()
    source_frames = list(range(first, last + 1))
    reference = imageio.read_frame(imageio.frame_path(input_pattern, first))
    selected_subjects = subject.normalize_subjects(
        subjects, first, last, reference.width, reference.height
    )
    id_entry = _check_id_map(id_map, first, last) if id_map else None
    sam_dependencies = None
    if selected_subjects:
        _check_subject_frames(input_pattern, reference, selected_subjects)
        # Fail before contacting ComfyUI or loading SAM if its dedicated runtime is absent.
        sam_dependencies = subject.cache_fingerprint(comfy_root())

    output_dir = os.path.dirname(os.path.abspath(output_pattern))
    os.makedirs(output_dir, exist_ok=True)
    input_stamp = imageio.sequence_stamp(input_pattern, source_frames)

    chunk_limit = PINNED_CHUNK_FRAMES if seam_mode == "pinned" else CHUNK_FRAMES
    overlap_val = 1 if seam_mode == "pinned" else OVERLAP_FRAMES
    target = layout(reference.width, reference.height, resolution)
    target["source_width"], target["source_height"] = reference.width, reference.height
    chunks = plan_chunks(first, last, seam_mode=seam_mode)

    params = {
        "version": CACHE_VERSION,
        "model": MODEL,
        "model_variant": model_variant,
        "seam_mode": seam_mode,
        "input": input_pattern,
        "input_stamp": input_stamp,
        "first": first,
        "last": last,
        "fps": fps,
        "resolution": int(resolution),
        "seed": int(seed),
        "layer": layer,
        "subjects": selected_subjects,
        "low_vram": bool(low_vram),
        "focus_subject": bool(focus_subject),
        "clean_edges": bool(clean_edges),
        "chunk_frames": chunk_limit,
        "overlap_frames": overlap_val,
        "subject_mask": {
            "reach": SUBJECT_REACH,
            "blur_px": SUBJECT_BLUR_PX,
        } if selected_subjects or id_entry else None,
        "sam_dependencies": sam_dependencies,
    }
    if id_entry:
        params["id_map"] = id_entry

    manifest = os.path.join(output_dir, "alphagen.json")
    cached = read_manifest(manifest)
    cache_valid = not force and _cache_matches(cached, params, config)
    cache_complete = cache_valid and all(
        os.path.isfile(imageio.frame_path(output_pattern, frame)) for frame in source_frames
    )
    if cache_complete:
        emit(progress, "setup", width=target["width"], height=target["height"],
             size=target["shorter_size"], chunks=len(chunks), first=first, last=last)
        return 0

    try:
        os.remove(manifest)
    except FileNotFoundError:
        pass

    # Cache 2: SAM clicks (independent of LTX resolution/seed/variant).
    sam_pattern, ran_sam = _ensure_sam_cache(
        output_dir, input_pattern, input_stamp, first, last,
        selected_subjects, id_entry, sam_dependencies, force, config, progress,
    )

    # Optional ROI focus computed from selection masks.
    roi_box = None
    if focus_subject and (sam_pattern is not None or id_entry):
        def _iter_masks():
            for frame_number in source_frames:
                mask, _ = _load_subject_masks(frame_number, sam_pattern, id_map, id_entry)
                if mask is not None:
                    yield mask

        roi_result = _compute_roi_box(reference.width, reference.height, _iter_masks())
        if roi_result == []:
            # Empty selection across the whole range: write zero mattes without calling LTX.
            emit(progress, "setup", width=target["width"], height=target["height"],
                 size=target["shorter_size"], chunks=1, first=first, last=last)
            written = 0
            for frame_number in source_frames:
                plate = imageio.read_frame(imageio.frame_path(input_pattern, frame_number))
                matte = np.zeros((plate.height, plate.width), dtype=np.float32)
                _write_final_frame(output_pattern, frame_number, plate, layer, matte, clean_edges)
                written += 1
            extra = {"roi_box": [], "processed_size": [target["width"], target["height"]]}
            try:
                with open(config["workflow"], "r", encoding="utf-8") as handle:
                    workflow = json.load(handle)
            except (OSError, ValueError):
                workflow = None
            if workflow is not None:
                empty_cond = EMPTY_COND_FILE if _find_empty_cond(config["root"]) else None
                model_paths = _model_paths(
                    config["root"], workflow, model_variant=model_variant, use_empty_cond=bool(empty_cond)
                )
                extra.update({
                    "workflow": config["workflow"],
                    "workflow_stamp": _file_stamp(config["workflow"]),
                    "model_stamps": [[path, _file_stamp(path)] for path in model_paths],
                })
                if empty_cond:
                    extra["empty_cond"] = empty_cond
            params.update(extra)
            _write_manifest(manifest, params)
            return written
        roi_box = roi_result

    if roi_box is not None:
        target = layout(roi_box[2] - roi_box[0], roi_box[3] - roi_box[1], resolution)
        target["source_width"], target["source_height"] = reference.width, reference.height

    # Cache 1: LTX raw matte (independent of subject cut / clean_edges).
    raw_pattern, ltx_meta = _ensure_ltx_raw_cache(
        output_dir, input_pattern, input_stamp, first, last, fps, resolution,
        seed, low_vram, model_variant, seam_mode, roi_box, target, chunks,
        force, config, ran_sam, progress,
    )

    # Cache 3: CPU composition (subject cut + optional clean edge colour).
    written = 0
    for frame_number in source_frames:
        plate = imageio.read_frame(imageio.frame_path(input_pattern, frame_number))
        matte = imageio.read_alpha(imageio.frame_path(raw_pattern, frame_number), RAW_LAYER)
        mask, others = _load_subject_masks(frame_number, sam_pattern, id_map, id_entry)
        if mask is not None:
            matte = _cut_to_subject(matte, mask, others)
        _write_final_frame(output_pattern, frame_number, plate, layer, matte, clean_edges)
        written += 1

    params.update({
        "roi_box": roi_box,
        "processed_size": [target["width"], target["height"]],
        **ltx_meta,
    })
    _write_manifest(manifest, params)
    return written
