import json
import os
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parent / "aitools"))
sys.path.insert(0, str(PROJECT_ROOT))

from alphagen import edges, pipeline  # noqa: E402
from aitools_engine.imageio import frame_path, read_alpha, read_frame  # noqa: E402


def _bundled_workflow():
    with open(pipeline.workflow_path(), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_exr(path, pixels, channelnames=("R", "G", "B")):
    height, width, channels = pixels.shape
    spec = oiio.ImageSpec(width, height, channels, oiio.FLOAT)
    spec.channelnames = list(channelnames)
    output = oiio.ImageOutput.create(str(path))
    assert output is not None and output.open(str(path), spec)
    try:
        assert output.write_image(np.ascontiguousarray(pixels, dtype=np.float32))
    finally:
        output.close()


def test_prepare_workflow_exr_dev_attention_empty_cond_and_pin(tmp_path):
    # Create alternative weights to verify flexible resolution
    dm = tmp_path / "models" / "diffusion_models"
    vae = tmp_path / "models" / "vae"
    dm.mkdir(parents=True)
    vae.mkdir(parents=True)
    (dm / "ltx-2.5-22b-dev-transformer-bf16.safetensors").write_bytes(b"x")
    (vae / "ltx-2.5-video-vae-conv-bf16.safetensors").write_bytes(b"x")

    graph = pipeline.prepare_workflow(
        _bundled_workflow(),
        "alphagen/job/clip_002.mp4",
        "alphagen/job/clip_002",
        768,
        42,
        exr_output=True,
        model_variant="dev",
        attention_backend="comfy kitchen attention",
        empty_cond=pipeline.EMPTY_COND_FILE,
        pin_image="alphagen/job/pin_002.png",
        comfy_root_path=str(tmp_path),
    )

    assert graph["4852"] == {
        "class_type": "SaveImageAdvanced",
        "inputs": {
            "images": [pipeline.DECODER, 0],
            "filename_prefix": "alphagen/job/clip_002",
            "format": "exr",
            "format.bit_depth": "16-bit float",
            "format.input_color_space": "linear",
        },
    }
    assert graph["5004:5602"]["inputs"]["unet_name"] == "ltx-2.5-22b-dev-transformer-bf16.safetensors"
    assert graph["5004:5601"]["inputs"]["vae_name"] == "ltx-2.5-video-vae-conv-bf16.safetensors"
    assert graph["5004:5607"] == {
        "class_type": "ModelAttentionBackend",
        "inputs": {"model": ["5004:5606", 0], "attention": "comfy kitchen attention"},
    }
    assert graph["5516:9101"] == {
        "class_type": "ModelSamplingLTXV",
        "inputs": {"model": ["5004:5607", 0], "max_shift": 2.05, "base_shift": 0.95},
    }
    assert graph["5516:9102"] == {
        "class_type": "RescaleCFG",
        "inputs": {"model": ["5516:9101", 0], "multiplier": 0.7},
    }
    assert graph["5516:4828"]["inputs"]["model"] == ["5516:9102", 0]
    assert graph["5516:4828"]["inputs"]["cfg"] == 1.0
    assert graph["5516:4831"]["inputs"]["sampler_name"] == "euler"
    assert graph["5516:4984"] == {
        "class_type": "LTXVScheduler",
        "inputs": {
            "steps": 15,
            "max_shift": 2.05,
            "base_shift": 0.95,
            "stretch": True,
            "terminal": 0.1,
        },
    }
    assert "5004:5605" not in graph
    assert "5014:2483" not in graph
    assert "5014:2612" not in graph
    assert graph["5014:2480"] == {
        "class_type": "LTXVLoadConditioning",
        "inputs": {"file_name": pipeline.EMPTY_COND_FILE, "device": "cpu"},
    }
    assert graph["5014:1241"]["inputs"]["positive"] == ["5014:2480", 0]
    assert graph["5014:1241"]["inputs"]["negative"] == ["5014:2480", 0]
    assert graph["9002:9201"] == {"class_type": "LoadImage", "inputs": {"image": "alphagen/job/pin_002.png"}}
    assert graph["9002:9202"] == {
        "class_type": "LTXVPreprocess",
        "inputs": {"image": ["9002:9201", 0], "img_compression": 18},
    }
    assert graph["9002:9203"] == {
        "class_type": "LTXVImgToVideoInplace",
        "inputs": {
            "vae": ["5004:5601", 0],
            "image": ["9002:9202", 0],
            "latent": ["9002:5012", 2],
            "strength": 1.0,
            "bypass": False,
        },
    }
    assert graph[pipeline.SAMPLER]["inputs"]["latent_image"] == ["9002:9203", 0]


def test_exr_matte_preserves_float32_precision_without_8bit_quantization(tmp_path):
    # Value between 1/255 (0.00392) and 2/255 (0.00784)
    val = 0.0055
    path = tmp_path / "clip_001_00001_.exr"
    _write_exr(path, np.full((32, 32, 3), val, dtype=np.float32))
    frames = list(pipeline._read_matte([str(path)], 1))
    assert frames[0].dtype == np.float32
    assert np.allclose(frames[0], val, atol=1e-5)

    fitted = pipeline.layout(16, 8, 544)
    restored = pipeline._restore_matte(frames[0], fitted, 16, 8)
    assert restored.dtype == np.float32
    assert np.allclose(restored, val, atol=1e-4)


def test_plan_chunks_pinned_uses_81f_and_1f_overlap():
    chunks = pipeline.plan_chunks(1001, 1200, seam_mode="pinned")
    assert [(c["first"], c["last"]) for c in chunks] == [
        (1001, 1081),
        (1081, 1161),
        (1161, 1200),
    ]
    assert chunks[0]["padded"] == 81
    assert chunks[1]["padded"] == 81
    assert chunks[2]["padded"] == 41


def test_free_comfy_models_skips_unload_when_vram_is_sufficient(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "_require_comfy_idle", lambda _cfg: None)
    monkeypatch.setattr(
        pipeline, "_request",
        lambda _cfg, path, **_kw: {"devices": [{"vram_free": 8 * 1024 ** 3}]},
    )

    class _DummyResp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b""

    def fake_urlopen(req, timeout=30):
        calls.append(req.full_url)
        return _DummyResp()

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen)
    cfg = {"host": "127.0.0.1", "port": 8188}

    # 8 GiB free >= 6 GiB -> skip /free
    pipeline._free_comfy_models(cfg, min_free_gib=6.0)
    assert calls == []

    # 8 GiB free < 10 GiB -> must call /free
    pipeline._free_comfy_models(cfg, min_free_gib=10.0)
    assert len(calls) == 1 and calls[0].endswith("/free")


def test_decoupled_caches_reuse_ltx_raw_and_sam_clicks(monkeypatch, tmp_path):
    # Create 2 real plate EXRs and a person map
    input_pattern = str(tmp_path / "plate.####.exr")
    id_dir = tmp_path / "people"
    id_dir.mkdir()
    id_pattern = str(id_dir / "id.####.exr")
    for f in (1001, 1002):
        _write_exr(frame_path(input_pattern, f), np.full((16, 32, 3), 0.4, dtype=np.float32))
        ids = np.zeros((16, 32, 1), dtype=np.float32)
        ids[:, :16, 0] = 1.0
        ids[:, 16:, 0] = 2.0
        _write_exr(frame_path(id_pattern, f), ids, channelnames=(pipeline.subject.ID_LAYER,))
    (id_dir / "analysis.json").write_text(json.dumps({"first": 1001, "last": 1002, "people": 2}), encoding="utf-8")

    wf = tmp_path / "workflow.json"
    wf.write_text("{}", encoding="utf-8")
    config = {"root": str(tmp_path / "comfy"), "workflow": str(wf), "host": "127.0.0.1", "port": 8188}

    ltx_calls = []
    sam_calls = []

    monkeypatch.setattr(pipeline, "_check_server", lambda _cfg, **_kw: {
        "devices": [{"vram_total": 24 * 1024 ** 3, "vram_free": 20 * 1024 ** 3}],
    })
    monkeypatch.setattr(pipeline, "_require_comfy_idle", lambda _cfg: None)
    monkeypatch.setattr(pipeline, "_free_comfy_models", lambda _cfg, **_kw: None)
    monkeypatch.setattr(pipeline, "_write_input_video", lambda *_a, **_kw: None)
    monkeypatch.setattr(pipeline.subject, "cache_fingerprint", lambda _r: {"model": "sam3.1"})

    def fake_run_workflow(_cfg, _in, prefix, _res, _seed, _status, _low, **_kw):
        ltx_calls.append(prefix)
        return prefix

    monkeypatch.setattr(pipeline, "_run_workflow", fake_run_workflow)
    monkeypatch.setattr(
        pipeline, "_read_matte",
        lambda _p, n: iter([np.full((32, 32), 200, dtype=np.uint8) for _ in range(n)]),
    )

    def fake_tracker(_in, first, last, out_pat, _subj, **_kw):
        sam_calls.append((first, last))
        for f in range(first, last + 1):
            ch = np.zeros((16, 32, 2), dtype=np.float32)
            ch[:, :16, 0] = 1.0
            _write_exr(frame_path(out_pat, f), ch, channelnames=(
                pipeline.subject.SUBJECT_LAYER, pipeline.subject.OTHERS_LAYER,
            ))

    monkeypatch.setattr(pipeline.subject, "run_tracker", fake_tracker)

    out_dir = tmp_path / "out"
    output_pattern = str(out_dir / "alpha.####.exr")

    # 1) Initial run with id_map=[1]
    assert pipeline.run(
        input_pattern, 1001, 1002, output_pattern, config=config,
        id_map={"pattern": id_pattern, "ids": [1]},
    ) == 2
    assert len(ltx_calls) == 1
    assert (out_dir / ".alphagen-ltx-raw" / "ltx_raw.json").is_file()

    # 2) Change id_map=[2] and enable clean_edges -> LTX raw cache MUST be reused!
    assert pipeline.run(
        input_pattern, 1001, 1002, output_pattern, config=config,
        id_map={"pattern": id_pattern, "ids": [2]}, clean_edges=True,
    ) == 2
    assert len(ltx_calls) == 1  # No extra LTX run!
    # Verify fg.red/green/blue were written
    img = oiio.ImageInput.open(frame_path(output_pattern, 1001))
    ch_names = list(img.spec().channelnames)
    img.close()
    assert {"alphagen.alpha", "fg.red", "fg.green", "fg.blue"} <= set(ch_names)

    # 3) Run with SAM clicks at seed=1234, then change seed=9999 -> SAM cache MUST be reused!
    assert pipeline.run(
        input_pattern, 1001, 1002, output_pattern, config=config,
        subjects=[[1001, 4, 4, 1, 1]], seed=1234,
    ) == 2
    assert len(sam_calls) == 1
    assert len(ltx_calls) == 1  # Same LTX params (seed=1234) reused raw cache!

    assert pipeline.run(
        input_pattern, 1001, 1002, output_pattern, config=config,
        subjects=[[1001, 4, 4, 1, 1]], seed=9999,
    ) == 2
    assert len(sam_calls) == 1  # SAM reused!
    assert len(ltx_calls) == 2  # LTX ran for new seed!

    # 4) force=True recomputes both SAM and LTX
    assert pipeline.run(
        input_pattern, 1001, 1002, output_pattern, config=config,
        subjects=[[1001, 4, 4, 1, 1]], seed=9999, force=True,
    ) == 2
    assert len(sam_calls) == 2
    assert len(ltx_calls) == 3


def test_focus_subject_roi_computation_and_empty_selection(monkeypatch, tmp_path):
    # Small subject in a 1000x1000 plate -> ROI expanded by min 64px and even-aligned
    mask = np.zeros((1000, 1000), dtype=np.float32)
    mask[400:500, 300:400] = 1.0
    roi = pipeline._compute_roi_box(1000, 1000, [mask])
    assert roi == [236, 336, 464, 564]
    assert all(v % 2 == 0 for v in roi)

    # Large subject covering >= 85% -> ROI disabled (None)
    big = np.ones((1000, 1000), dtype=np.float32)
    assert pipeline._compute_roi_box(1000, 1000, [big]) is None

    # Empty mask -> []
    empty = np.zeros((1000, 1000), dtype=np.float32)
    assert pipeline._compute_roi_box(1000, 1000, [empty]) == []

    # Empty selection with focus_subject=True returns zero mattes without calling LTX
    input_pattern = str(tmp_path / "plate.####.exr")
    _write_exr(frame_path(input_pattern, 1001), np.full((16, 32, 3), 0.5, dtype=np.float32))
    id_dir = tmp_path / "people"
    id_dir.mkdir()
    id_pattern = str(id_dir / "id.####.exr")
    _write_exr(frame_path(id_pattern, 1001), np.zeros((16, 32, 1), dtype=np.float32),
               channelnames=(pipeline.subject.ID_LAYER,))
    (id_dir / "analysis.json").write_text(json.dumps({"first": 1001, "last": 1001, "people": 1}), encoding="utf-8")

    monkeypatch.setattr(pipeline, "_check_server", lambda *_a, **_kw: pytest.fail("LTX must not be called"))
    output_pattern = str(tmp_path / "out" / "alpha.####.exr")
    written = pipeline.run(
        input_pattern, 1001, 1001, output_pattern,
        config={"root": str(tmp_path), "workflow": str(tmp_path / "w.json"), "host": "127.0.0.1", "port": 8188},
        id_map={"pattern": id_pattern, "ids": [1]},
        focus_subject=True,
    )
    assert written == 1
    assert read_alpha(frame_path(output_pattern, 1001), "alphagen.alpha").max() == 0.0


def _comfy_to_scene_linear(value, colorspace):
    """Mirror ComfyUI SaveImageAdvanced._to_scene_linear for sRGB vs linear."""
    arr = np.asarray(value, dtype=np.float32)
    if colorspace == "sRGB":
        low = arr / 12.92
        high = ((np.maximum(arr, 0.0) + 0.055) / 1.055) ** 2.4
        return np.where(arr <= 0.04045, low, high).astype(np.float32)
    if colorspace == "linear":
        return arr
    raise ValueError(colorspace)


def test_exr_input_color_space_linear_preserves_midtones_and_pinned_chunks(tmp_path):
    from PIL import Image

    graph = pipeline.prepare_workflow(
        _bundled_workflow(),
        "alphagen/job/clip_001.mp4",
        "alphagen/job/clip_001",
        544,
        1234,
        exr_output=True,
    )
    cs = graph["4852"]["inputs"]["format.input_color_space"]
    assert cs == "linear"

    # Control: ComfyUI "sRGB" corrupts 0.5 -> ~0.214041 on chunk 1 and ~0.037649 after pinned chunk 2.
    srgb_chunk1 = float(_comfy_to_scene_linear(0.5, "sRGB"))
    assert srgb_chunk1 == pytest.approx(0.214041, abs=1e-4)
    bad_pin = tmp_path / "bad_pin.png"
    pipeline._save_pin_image(np.full((8, 8), srgb_chunk1, dtype=np.float32), str(bad_pin))
    reloaded_bad = np.asarray(Image.open(bad_pin).convert("L"), dtype=np.float32) / 255.0
    assert float(_comfy_to_scene_linear(reloaded_bad, "sRGB").mean()) < 0.05

    # Normal single-chunk EXR round-trip preserves 0.5 exactly in float.
    normal_exr = tmp_path / "normal_00001_.exr"
    chunk1_tensor = np.full((16, 16, 3), 0.5, dtype=np.float32)
    _write_exr(normal_exr, _comfy_to_scene_linear(chunk1_tensor, cs))
    chunk1_read = next(pipeline._read_matte([str(normal_exr)], 1))
    assert float(chunk1_read.mean()) == pytest.approx(0.5, abs=1e-4)

    # Pinned seam round-trip: chunk 1 -> _save_pin_image -> LoadImage -> chunk 2 EXR -> _read_matte.
    pin_png = tmp_path / "pin_002.png"
    pipeline._save_pin_image(chunk1_read, str(pin_png))
    chunk2_tensor = np.repeat(
        (np.asarray(Image.open(pin_png).convert("L"), dtype=np.float32) / 255.0)[..., None],
        3,
        axis=-1,
    )
    pinned_exr = tmp_path / "pinned_00001_.exr"
    _write_exr(pinned_exr, _comfy_to_scene_linear(chunk2_tensor, cs))
    chunk2_read = next(pipeline._read_matte([str(pinned_exr)], 1))
    assert float(chunk2_read.mean()) == pytest.approx(0.5, abs=1.0 / 255.0)


def test_focus_subject_empty_selection_hits_cache_with_models_on_disk(monkeypatch, tmp_path):
    input_pattern = str(tmp_path / "plate.####.exr")
    _write_exr(frame_path(input_pattern, 1001), np.full((16, 32, 3), 0.5, dtype=np.float32))
    id_dir = tmp_path / "people"
    id_dir.mkdir()
    id_pattern = str(id_dir / "id.####.exr")
    _write_exr(frame_path(id_pattern, 1001), np.zeros((16, 32, 1), dtype=np.float32),
               channelnames=(pipeline.subject.ID_LAYER,))
    (id_dir / "analysis.json").write_text(json.dumps({"first": 1001, "last": 1001, "people": 1}), encoding="utf-8")

    wf = _bundled_workflow()
    wf_path = tmp_path / "workflow.json"
    wf_path.write_text(json.dumps(wf), encoding="utf-8")
    comfy_root = tmp_path / "comfy"
    for model_path in pipeline._model_paths(str(comfy_root), wf, model_variant="distilled", use_empty_cond=False):
        p = Path(model_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    monkeypatch.setattr(pipeline, "_check_server", lambda *_a, **_kw: pytest.fail("LTX must not be called"))
    config = {"root": str(comfy_root), "workflow": str(wf_path), "host": "127.0.0.1", "port": 8188}
    output_pattern = str(tmp_path / "out" / "alpha.####.exr")

    first_run = pipeline.run(
        input_pattern, 1001, 1001, output_pattern,
        config=config, id_map={"pattern": id_pattern, "ids": [1]}, focus_subject=True,
    )
    assert first_run == 1

    manifest = json.loads((tmp_path / "out" / "alphagen.json").read_text(encoding="utf-8"))
    assert manifest["workflow"] == str(wf_path)
    assert manifest["workflow_stamp"] == pipeline._file_stamp(str(wf_path))
    assert manifest["model_stamps"]

    second_run = pipeline.run(
        input_pattern, 1001, 1001, output_pattern,
        config=config, id_map={"pattern": id_pattern, "ids": [1]}, focus_subject=True,
    )
    assert second_run == 0


def test_clean_edge_colour_preserves_hdr_interior_and_cleans_spill():
    h, w = 64, 64
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)

    # Background: bright green (0, 1, 0)
    rgb[:, :] = [0.0, 1.0, 0.0]
    # Solid foreground interior: HDR red (2.5, 0.2, 0.1)
    rgb[16:48, 16:48] = [2.5, 0.2, 0.1]
    alpha[16:48, 16:48] = 1.0
    # Semi-transparent edge contaminated with green background
    alpha[14:16, 16:48] = 0.4
    rgb[14:16, 16:48] = 0.4 * np.array([2.5, 0.2, 0.1]) + 0.6 * np.array([0.0, 1.0, 0.0])

    alpha_before = alpha.copy()
    cleaned = edges.clean_edge_colour(rgb, alpha, is_float=True)

    # Alpha is untouched
    assert np.array_equal(alpha, alpha_before)
    # Solid interior (away from 2px erosion) is bit-identical, preserving HDR > 1.0
    assert np.array_equal(cleaned[20:44, 20:44], rgb[20:44, 20:44])
    assert cleaned[30, 30, 0] == pytest.approx(2.5)
    # Edge spill was reduced (green channel dropped, red channel increased toward FG)
    assert cleaned[15, 32, 1] < rgb[15, 32, 1]
    assert cleaned[15, 32, 0] > rgb[15, 32, 0]
