import json
import os
import re
import sys
from pathlib import Path

import av
import numpy as np
import OpenImageIO as oiio
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parent / "aitools"))
sys.path.insert(0, str(PROJECT_ROOT))

from alphagen import pipeline  # noqa: E402
from aitools_engine.imageio import frame_path  # noqa: E402


def _bundled_workflow():
    with open(pipeline.workflow_path(), "r", encoding="utf-8") as handle:
        return json.load(handle)


def test_models_are_found_through_extra_model_paths(tmp_path):
    root, other = tmp_path / "ComfyUI", tmp_path / "other drive"
    for folder in (root / "models" / "vae", other / "models" / "unet"):
        folder.mkdir(parents=True)
    (root / "models" / "vae" / "local.safetensors").write_bytes(b"")
    (other / "models" / "unet" / "far.safetensors").write_bytes(b"")
    (root / "extra_model_paths.yaml").write_text(
        "# comment\nelsewhere:\n  base_path: {}/\n  vae: models/vae/\n"
        "  diffusion_models: |\n    models/diffusion_models/\n    models/unet/\n".format(other.as_posix()),
        encoding="utf-8")
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "far.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "local.safetensors"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "missing.safetensors"}},
    }
    assert [os.path.normpath(path) for path in pipeline._model_paths(str(root), workflow)] == sorted([
        str(other / "models" / "unet" / "far.safetensors"),
        str(root / "models" / "vae" / "local.safetensors"),
        str(root / "models" / "text_encoders" / "missing.safetensors"),
    ])


def test_bundled_workflow_is_closed_and_needs_only_alpha_gen_models():
    workflow = _bundled_workflow()
    for node in workflow.values():
        for value in node["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                assert value[0] in workflow
    names = sorted(os.path.basename(path) for path in pipeline._model_paths("root", workflow))
    assert names == sorted([
        "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
        "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
        "ltx-2.5-video-vae-bf16.safetensors",
        pipeline.MODEL,
    ])
    assert not {"TextGenerateLTX2Prompt", "GemmaAPITextEncode", "LoadImage",
                "VAEEncodeAudio", "LTXVSetAudioRefTokens", "LTXVConcatAVLatent",
                "LTXVSeparateAVLatent", "LTXVAudioVAEDecode", "CreateVideo"} & {
        node["class_type"] for node in workflow.values()
    }
    assert all(
        node["inputs"]["text"] == "" for node in workflow.values() if node["class_type"] == "CLIPTextEncode"
    )




@pytest.mark.parametrize("total,free,forced,expected", [
    (8 * 1024 ** 3, 7 * 1024 ** 3, False, True),
    (8 * 1024 ** 3 + 1, 0, False, False),
    (24 * 1024 ** 3, 1 * 1024 ** 3, False, False),
    (24 * 1024 ** 3, 7 * 1024 ** 3, True, True),
])
def test_decode_budget_does_not_mistake_loaded_models_for_a_small_gpu(total, free, forced, expected):
    stats = {"devices": [{"vram_total": total, "vram_free": free}]}
    assert pipeline._small_decode(stats, forced) is expected


def test_decode_budget_rejects_missing_device_memory():
    with pytest.raises(RuntimeError):
        pipeline._small_decode({"devices": []})


def test_prepared_workflow_rejects_a_different_adapter():
    workflow = _bundled_workflow()
    workflow["5004:5606"]["inputs"]["strength_model"] = 0.6
    with pytest.raises(ValueError):
        pipeline.prepare_workflow(workflow, "clip.mp4", "clip", 544, 1)


@pytest.mark.parametrize("count", [122, 144, 227, 245, 331])
def test_long_shots_keep_context_and_cover_every_frame(count):
    first, last = 1001, 1000 + count
    chunks = pipeline.plan_chunks(first, last)
    assert chunks[0]["first"] == first
    assert chunks[-1]["last"] == last
    assert all(chunk["count"] == 121 and chunk["padded"] == 121 for chunk in chunks)
    for earlier, later in zip(chunks, chunks[1:]):
        assert earlier["first"] < later["first"]
        assert earlier["last"] - later["first"] + 1 >= 16
    assert all(
        any(chunk["first"] <= frame <= chunk["last"] for chunk in chunks)
        for frame in range(first, last + 1)
    )


def test_layout_preserves_aspect_and_model_limits():
    fitted = pipeline.layout(3840, 2160, 1088)

    assert (fitted["width"], fitted["height"]) == (1888, 1056)
    assert fitted["width"] <= 1920 and fitted["height"] <= 1088
    assert fitted["width"] % 32 == 0 and fitted["height"] % 32 == 0
    assert fitted["shorter_size"] == 1056


def test_restore_matte_removes_letterbox_padding():
    fitted = pipeline.layout(16, 8, 544)
    padded = np.zeros((fitted["height"], fitted["width"]), dtype=np.uint8)
    left, top = fitted["left"], fitted["top"]
    padded[top:top + fitted["content_height"], left:left + fitted["content_width"]] = 160

    restored = pipeline._restore_matte(padded, fitted, 16, 8)

    assert restored.shape == (8, 16)
    assert np.allclose(restored, 160 / 255.0)


def _write_exr(path, pixels):
    height, width, channels = pixels.shape
    spec = oiio.ImageSpec(width, height, channels, oiio.FLOAT)
    spec.channelnames = ["R", "G", "B"]
    output = oiio.ImageOutput.create(str(path))
    assert output is not None and output.open(str(path), spec)
    try:
        assert output.write_image(np.ascontiguousarray(pixels, dtype=np.float32))
    finally:
        output.close()


class _FakeFrame:
    width = 16
    height = 8
    is_float = False
    rgb = np.full((8, 16, 3), 0.5, dtype=np.float32)
    origin = (0, 0)


def _mock_pipeline_io(monkeypatch, tmp_path, *, cache_valid=False, chunk_values=None):
    workflow = tmp_path / "workflow.json"
    workflow.write_text("{}", encoding="utf-8")
    config = {"root": str(tmp_path / "comfy"), "workflow": str(workflow), "host": "127.0.0.1", "port": 8188}
    values = chunk_values or {}
    writes = {}
    raw_store = {}
    calls = []

    monkeypatch.setattr(pipeline.imageio, "read_frame", lambda _path: _FakeFrame())
    monkeypatch.setattr(pipeline.imageio, "sequence_stamp", lambda _pattern, _frames: [])
    monkeypatch.setattr(pipeline, "read_manifest", lambda _path: {"cached": True})
    monkeypatch.setattr(pipeline, "_cache_matches", lambda *_args, **_kwargs: cache_valid)
    monkeypatch.setattr(pipeline, "_check_server", lambda _config, **_kwargs: {
        "devices": [{"vram_total": 24 * 1024 ** 3}],
    })
    monkeypatch.setattr(pipeline, "_write_input_video", lambda *_args, **_kwargs: None)

    def run_workflow(_config, _input, prefix, _resolution, _seed, _status, _low_vram, **_kwargs):
        calls.append(prefix)
        return prefix

    def read_matte(path, expected_frames):
        index = int(re.search(r"clip_(\d+)$", path).group(1))
        value = values.get(index, 128)
        return iter([np.full((32, 32), value, dtype=np.uint8) for _ in range(expected_frames)])

    def write_channels(path, _frame, channels, _software):
        frame = int(Path(path).stem.rsplit(".", 1)[1])
        if pipeline.RAW_LAYER in channels:
            raw_store[str(path)] = np.array(channels[pipeline.RAW_LAYER], copy=True)
        if "alphagen.alpha" in channels:
            writes[frame] = np.array(channels["alphagen.alpha"], copy=True)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).touch()

    orig_read_alpha = pipeline.imageio.read_alpha

    def read_alpha(path, name=None):
        if name == pipeline.RAW_LAYER and str(path) in raw_store:
            return raw_store[str(path)]
        return orig_read_alpha(path, name)

    monkeypatch.setattr(pipeline, "_run_workflow", run_workflow)
    monkeypatch.setattr(pipeline, "_read_matte", read_matte)
    monkeypatch.setattr(pipeline.imageio, "write_channels", write_channels)
    monkeypatch.setattr(pipeline.imageio, "read_alpha", read_alpha)
    return config, calls, writes




@pytest.mark.parametrize("cached_low_vram,requested_low_vram,expect_hit", [
    (False, False, True), (True, True, True),
    (False, True, False), (True, False, False),
])
def test_complete_cache_requires_same_decode_override_without_comfyui(
    tmp_path, cached_low_vram, requested_low_vram, expect_hit
):
    input_pattern = str(tmp_path / "plate.####.exr")
    output_pattern = str(tmp_path / "alpha.####.exr")
    pixels = np.full((8, 16, 3), 0.18, dtype=np.float32)
    _write_exr(frame_path(input_pattern, 1001), pixels)
    _write_exr(frame_path(output_pattern, 1001), pixels)
    fitted = pipeline.layout(16, 8, 544)
    root = tmp_path / "missing-comfy"
    workflow = str(root / "workflow.json")
    params = {
        "version": pipeline.CACHE_VERSION,
        "model": pipeline.MODEL,
        "model_variant": "distilled",
        "seam_mode": "overlap",
        "model_stamps": [[str(root / "models" / "loras" / pipeline.MODEL), [1, 1]]],
        "workflow": workflow,
        "workflow_stamp": [1, 1],
        "input": input_pattern,
        "input_stamp": pipeline.imageio.sequence_stamp(input_pattern, [1001]),
        "first": 1001,
        "last": 1001,
        "fps": 24.0,
        "resolution": 544,
        "processed_size": [fitted["width"], fitted["height"]],
        "seed": 1234,
        "layer": "alphagen.alpha",
        "subjects": None,
        "low_vram": cached_low_vram,
        "focus_subject": False,
        "clean_edges": False,
        "chunk_frames": pipeline.CHUNK_FRAMES,
        "overlap_frames": pipeline.OVERLAP_FRAMES,
        "subject_mask": None,
        "sam_dependencies": None,
    }
    pipeline._write_manifest(str(tmp_path / "alphagen.json"), params)
    config = {
        "root": str(root),
        "workflow": workflow,
        "host": "127.0.0.1",
        "port": 8188,
    }

    if expect_hit:
        assert pipeline.run(
            input_pattern, 1001, 1001, output_pattern,
            config=config, low_vram=requested_low_vram,
        ) == 0
    else:
        with pytest.raises(RuntimeError):
            pipeline.run(
                input_pattern, 1001, 1001, output_pattern,
                config=config, low_vram=requested_low_vram,
            )
        assert not (tmp_path / "alphagen.json").exists()


def test_partial_multichunk_cache_recomputes_the_whole_shot(monkeypatch, tmp_path):
    config, calls, _writes = _mock_pipeline_io(monkeypatch, tmp_path, cache_valid=True)
    output_dir = tmp_path / "cache"
    output_dir.mkdir()
    input_pattern = str(tmp_path / "plate.####.exr")
    output_pattern = str(output_dir / "alpha.####.exr")
    for frame in range(1001, 1123):
        if frame != 1050:
            Path(frame_path(output_pattern, frame)).touch()

    written = pipeline.run(input_pattern, 1001, 1122, output_pattern, config=config)

    assert written == 122
    assert len(calls) == len(pipeline.plan_chunks(1001, 1122)) == 2
    assert all(Path(frame_path(output_pattern, frame)).is_file() for frame in range(1001, 1123))


def test_run_blends_estimates_at_multiple_seams(monkeypatch, tmp_path):
    config, calls, writes = _mock_pipeline_io(
        monkeypatch, tmp_path, cache_valid=False, chunk_values={1: 51, 2: 128, 3: 204}
    )
    input_pattern = str(tmp_path / "plate.####.exr")
    output_pattern = str(tmp_path / "cache" / "alpha.####.exr")

    written = pipeline.run(input_pattern, 1001, 1331, output_pattern, config=config)

    assert written == 331
    assert len(calls) == 3
    assert len(writes) == 331
    assert np.allclose(writes[1106], 51 / 255.0, atol=1e-3)
    assert np.allclose(writes[1121], 128 / 255.0, atol=1e-3)
    assert np.allclose(writes[1113], (51 * (1 - 7 / 15) + 128 * (7 / 15)) / 255.0, atol=2e-3)
    assert np.allclose(writes[1211], 128 / 255.0, atol=1e-3)
    assert np.allclose(writes[1226], 204 / 255.0, atol=1e-3)


def test_failed_forced_run_leaves_no_valid_manifest(monkeypatch, tmp_path):
    config, _calls, _writes = _mock_pipeline_io(monkeypatch, tmp_path, cache_valid=True)
    output_dir = tmp_path / "cache"
    output_dir.mkdir()
    output_pattern = str(output_dir / "alpha.####.exr")
    manifest = output_dir / "alphagen.json"
    manifest.write_text("old cache", encoding="utf-8")

    def fail_workflow(*_args):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(pipeline, "_run_workflow", fail_workflow)

    with pytest.raises(RuntimeError):
        pipeline.run(
            str(tmp_path / "plate.####.exr"), 1001, 1001, output_pattern,
            config=config, force=True,
        )

    assert not manifest.exists()


@pytest.mark.parametrize("point", [
    [1000, 2, 2],
    [1001.5, 2, 2],
    [1001, float("nan"), 2],
    [1001, 2, float("inf")],
    [1001, -0.01, 2],
    [1001, 16, 2],
    [1001, 2, 8],
    [1001, 2],
    [1001, 2, 2, 0, 1],
    [1001, 2, 2, 1.5, 1],
    [1001, 2, 2, 1, 2],
    [1001, 2, 2, 1, 0],
])
def test_invalid_subject_points_fail_before_comfy_or_sam(monkeypatch, tmp_path, point):
    monkeypatch.setattr(pipeline.imageio, "read_frame", lambda _path: _FakeFrame())
    monkeypatch.setattr(
        pipeline, "_check_server", lambda _config: pytest.fail("ComfyUI must not be contacted")
    )

    with pytest.raises(ValueError):
        pipeline.run(
            str(tmp_path / "plate.####.exr"),
            1001,
            1002,
            str(tmp_path / "alpha.####.exr"),
            config={"root": str(tmp_path)},
            subjects=[point],
        )

def test_clicks_on_one_subject_seed_sam_together():
    subjects = pipeline.subject.normalize_subjects(
        [[1005, 1, 1, 2, 1], [1001, 2, 2], [1005, 3, 3, 2, 0], [1001, 4, 4, 1, True]], 1001, 1009, 16, 8,
    )
    assert subjects[1] == [1001, 2.0, 2.0, 2, 1]
    assert pipeline.subject.prompt_groups(subjects) == [
        ((1, 1001), [(4.0, 4.0, 1)]),
        ((2, 1001), [(2.0, 2.0, 1)]),
        ((2, 1005), [(1.0, 1.0, 1), (3.0, 3.0, 0)]),
    ]


def test_input_video_is_padded_yuv444p_and_has_no_audio(tmp_path):
    pattern = str(tmp_path / "plate.####.exr")
    _write_exr(frame_path(pattern, 1001), np.full((8, 16, 3), 0.18, dtype=np.float32))
    _write_exr(frame_path(pattern, 1002), np.full((8, 16, 3), 0.32, dtype=np.float32))
    chunk = pipeline.plan_chunks(1001, 1002)[0]
    fitted = pipeline.layout(16, 8, 544)
    fitted["source_width"], fitted["source_height"] = 16, 8
    output = tmp_path / "clip.mp4"

    pipeline._write_input_video(pattern, chunk, fitted, str(output), 24.0)
    with av.open(str(output)) as video:
        assert (video.streams.video[0].width, video.streams.video[0].height) == (32, 32)
        assert video.streams.video[0].format.name == "yuv444p"
        assert len(video.streams.audio) == 0
        assert len(list(video.decode(video=0))) == 9


def test_person_map_keeps_only_the_picked_people(monkeypatch, tmp_path):
    config, _calls, writes = _mock_pipeline_io(monkeypatch, tmp_path)
    ids = np.zeros((8, 16), dtype=np.float32)
    ids[:, :8], ids[:, 8:] = 1, 2
    monkeypatch.setattr(pipeline, "read_manifest",
                        lambda path: {"first": 1001, "last": 1001} if path.endswith("analysis.json") else {})
    orig_read_alpha = pipeline.imageio.read_alpha
    monkeypatch.setattr(pipeline.imageio, "read_alpha",
                        lambda path, name=None: ids if name == pipeline.subject.ID_LAYER else orig_read_alpha(path, name))
    input_pattern = str(tmp_path / "plate.####.exr")
    output_pattern = str(tmp_path / "cache" / "alpha.####.exr")
    id_map = {"pattern": str(tmp_path / "people" / "id.####.exr"), "ids": [2]}

    assert pipeline.run(input_pattern, 1001, 1001, output_pattern, config=config, id_map=id_map) == 1
    assert writes[1001][:, 0].max() < 0.01  # person 1 is cut; only the 4 px dilation leaks in
    assert np.allclose(writes[1001][:, 13:], 128 / 255.0, atol=1e-3)

    monkeypatch.setattr(pipeline, "read_manifest", lambda _path: {"first": 1001, "last": 1000})
    with pytest.raises(ValueError, match="does not cover"):
        pipeline.run(input_pattern, 1001, 1001, output_pattern, config=config, id_map=id_map)


def test_hole_inside_a_person_is_filled_but_not_the_gap_between_people():
    pytest.importorskip("scipy")
    ids = np.zeros((9, 12), np.float32)
    ids[1:8, 1:5] = 1
    ids[3:5, 2:4] = 0  # lens-sized hole
    ids[1:8, 6:10] = 2
    pipeline.subject._fill_person_holes(ids)
    assert ids[3, 2] == 1 and ids[4, 3] == 1
    assert ids[4, 5] == 0  # the gap between people stays empty


def test_matte_is_saved_lossless_from_the_decoder():
    graph = pipeline.prepare_workflow(_bundled_workflow(), "clip.mp4", "alphagen/job/clip_001", 544, 1)
    assert graph["4852"] == {"class_type": "SaveImage", "inputs": {
        "images": [pipeline.DECODER, 0], "filename_prefix": "alphagen/job/clip_001"}}


def test_png_mattes_are_read_in_order_and_counted(tmp_path):
    from PIL import Image
    paths = []
    for index, value in enumerate((10, 200)):
        path = tmp_path / "clip_001_{:05d}_.png".format(index + 1)
        Image.new("RGB", (4, 2), (value,) * 3).save(path)
        paths.append(str(path))
    assert [frame[0, 0] for frame in pipeline._read_matte(paths, 2)] == [10, 200]
    with pytest.raises(ValueError):
        list(pipeline._read_matte(paths, 3))
    with pytest.raises(ValueError):
        list(pipeline._read_matte(paths, 1))


def test_clean_ids_drops_specks_but_keeps_fingers():
    pytest.importorskip("scipy")
    ids = np.zeros((500, 500), np.float32)
    ids[100:400, 100:300] = 1
    ids[100:400, 320:480] = 2
    ids[200:203, 300:340] = 1  # a thin finger joined to the body, over the neighbour
    ids[50:53, 400:403] = 1    # a speck over someone else
    ids[150:152, 320:480] = 1  # a sliver across the neighbour
    cleaned = pipeline.subject._clean_ids(ids.copy())
    assert cleaned[201, 330] == 1 and cleaned[51, 401] == 0
    assert cleaned[151, 400] == 0


def test_dark_frames_are_brightened_and_bright_ones_left_alone():
    torch = pytest.importorskip("torch")
    dark = torch.full((3, 10, 10), 0.1)
    assert torch.allclose(pipeline.subject.leveled(dark), torch.full((3, 10, 10), 0.4))  # capped gain
    bright = torch.linspace(0, 1, 300).view(3, 10, 10)
    assert torch.equal(pipeline.subject.leveled(bright), bright)


def test_steady_ids_fix_short_blips_but_keep_fast_motion():
    row = lambda *v: np.array([v], np.float32)
    before = row(2, 2, 0, 2)
    current = row(1, 0, 3, 0)  # swapped, dropped, a fast hand passing, gap of two frames (first)
    after = row(2, 2, 0, 0)
    after2 = row(2, 2, 0, 2)
    assert pipeline.subject.steady_ids([None, before, current, after, after2]).tolist() == [[2, 2, 3, 2]]
    assert pipeline.subject.steady_ids([None, None, current, after, after2]).tolist() == current.tolist()


def test_cut_keeps_what_touches_the_subject_and_splits_from_the_others():
    pytest.importorskip("scipy")
    matte = np.zeros((100, 200), dtype=np.float32)
    matte[20:80, 10:60] = 1.0   # picked person
    matte[40:50, 60:90] = 1.0   # held prop SAM missed, touching the person
    matte[20:80, 120:190] = 1.0  # someone else, not touching
    mask = np.zeros_like(matte)
    mask[20:80, 10:60] = 1.0
    cut = pipeline._cut_to_subject(matte, mask)
    assert cut[45, 85] > 0.99  # the prop stays whole
    assert cut[50, 150] == 0   # a part that does not touch the subject goes
    others = np.zeros_like(matte)
    others[20:80, 70:100] = 1.0  # a person standing right by the prop
    assert pipeline._cut_to_subject(matte, mask, others)[45, 85] == 0  # nearer to them than to the pick


def test_each_seed_tracks_halfway_to_its_neighbours():
    intervals = pipeline.subject.sam3.intervals
    assert intervals([5], 10) == [(5, 0, 9)]
    assert intervals([2, 8], 10) == [(2, 0, 4), (8, 5, 9)]
    assert intervals([0, 1, 9], 10) == [(0, 0, 0), (1, 1, 4), (9, 5, 9)]


def test_reversed_frames_come_back_as_float_in_reverse_order():
    torch = pytest.importorskip("torch")
    size = pipeline.subject.sam3.SIZE
    pixels = np.zeros((3, size, size, 3), np.uint8)
    pixels[0], pixels[2] = 255, 51
    frames = pipeline.subject.sam3.Frames(pixels, reverse=True)
    assert frames.shape == (3, 3, size, size)
    first = frames[slice(0, 1)]  # one reversed frame: a negative stride torch would refuse
    assert first.dtype == torch.float32 and torch.allclose(first, torch.full_like(first, 0.2))
    assert float(frames[slice(2, 3)].max()) == 1.0


def _comfy(tmp_path, checkpoint=True):
    root = tmp_path / "ComfyUI"
    (root / "comfy" / "ldm" / "sam3").mkdir(parents=True)
    (root / "comfy" / "ldm" / "sam3" / "tracker.py").write_text("")
    if checkpoint:
        (root / pipeline.subject.sam3.CHECKPOINT).parent.mkdir(parents=True)
        (root / pipeline.subject.sam3.CHECKPOINT).write_bytes(b"")
    (tmp_path / "python_embeded").mkdir()
    (tmp_path / "python_embeded" / "python.exe").write_bytes(b"")
    return str(root)


def test_sam_runs_in_the_portable_comfyui_python(monkeypatch, tmp_path):
    monkeypatch.delenv("ALPHAGEN_COMFY_PYTHON", raising=False)
    assert pipeline.subject.runtime(_comfy(tmp_path)) == str(tmp_path / "python_embeded" / "python.exe")


def test_missing_sam3_checkpoint_is_reported(monkeypatch, tmp_path):
    monkeypatch.delenv("ALPHAGEN_COMFY_PYTHON", raising=False)
    with pytest.raises(RuntimeError, match="checkpoint"):
        pipeline.subject.runtime(_comfy(tmp_path, checkpoint=False))


def _fake_worker(monkeypatch, tmp_path, answer, info):
    """Stand in for the SAM 3.1 process: record its job and leave ``answer`` as its result."""
    jobs, writes = [], {}
    monkeypatch.setattr(pipeline.subject, "runtime", lambda _root: "python")
    monkeypatch.setattr(pipeline.subject, "_square_frames", lambda *_args: _FakeFrame())

    def worker(_python, _root, arguments, _poll):
        jobs.append(json.loads(arguments[arguments.index("--job") + 1]))
        np.save(arguments[arguments.index("--output") + 1], answer)
        return info

    monkeypatch.setattr(pipeline.subject, "_run_worker", worker)
    monkeypatch.setattr(pipeline.subject.sam3, "SIZE", 8)
    import aitools_engine.imageio as imageio
    monkeypatch.setattr(imageio, "write_channels",
                        lambda path, _frame, channels, _software: writes.__setitem__(path, channels))
    return jobs, writes


def test_clicks_reach_sam_on_its_square_grid_and_come_back_at_plate_size(monkeypatch, tmp_path):
    answer = np.zeros((2, 8, 8), np.uint8)
    answer[:, :, :4] = 1
    jobs, writes = _fake_worker(monkeypatch, tmp_path, answer, {})
    subjects = [[1002, 4, 2, 1, 1], [1002, 12, 6, 1, 0]]
    pipeline.subject.run_tracker("plate.####.exr", 1001, 1002, str(tmp_path / "s.####.exr"), subjects, comfy_root="c")

    assert jobs == [{"mode": "clicks", "seeds": [[1, 1, [[2.0, 2.0, 1], [6.0, 6.0, 0]]]]}]  # 16x8 plate -> 8x8
    mask = writes[str(tmp_path / "s.1002.exr")][pipeline.subject.SUBJECT_LAYER]
    assert mask.shape == (8, 16) and mask[4, 2] == 1 and mask[4, 12] == 0


def test_clicks_can_also_bring_back_what_to_leave_out(monkeypatch, tmp_path):
    answer = np.zeros((1, 8, 8), np.uint8)
    answer[:, :, :4], answer[:, :, 6:] = 1, 2
    jobs, writes = _fake_worker(monkeypatch, tmp_path, answer, {})
    pipeline.subject.run_tracker("plate.####.exr", 1001, 1001, str(tmp_path / "s.####.exr"), [[1001, 4, 2, 1, 1]],
                                 comfy_root="c", others=True, detect=False)

    assert jobs[0]["others"] is True and jobs[0]["detect"] is False
    channels = writes[str(tmp_path / "s.1001.exr")]
    assert channels[pipeline.subject.SUBJECT_LAYER][4, 2] == 1 and channels[pipeline.subject.SUBJECT_LAYER][4, 14] == 0
    assert channels[pipeline.subject.OTHERS_LAYER][4, 14] == 1 and channels[pipeline.subject.OTHERS_LAYER][4, 2] == 0


class _FakeSam:
    """Clicks select the columns around them; the detector finds a person in columns 0-3 and one in 4-5."""

    def __init__(self):
        self.intervals_seen = []

    def segment(self, _pixel, points):
        import torch
        mask = torch.zeros((8, 8), dtype=torch.bool)
        for x, _y, label in points:
            if label:
                mask[:, max(0, int(x) - 1):int(x) + 2] = True
        return mask

    def track(self, frames, initial=None, detect=False, detect_interval=1):
        import torch
        if detect:
            self.intervals_seen.append(detect_interval)
            people = torch.zeros((frames.shape[0], 2, 8, 8), dtype=torch.bool)
            people[:, 0, :, :4], people[:, 1, :, 4:6] = True, True
            return people
        return initial.bool()[None].expand(frames.shape[0], *initial.shape)


def test_left_out_are_the_excluded_areas_and_the_people_outside_the_pick(monkeypatch):
    pytest.importorskip("torch")
    sam3 = pipeline.subject.sam3
    monkeypatch.setattr(sam3, "SIZE", 8)
    pixels = np.zeros((2, 8, 8, 3), np.uint8)
    seeds = [[1, 0, [[1, 1, 1], [7, 1, 0]]]]

    sam = _FakeSam()
    result, _info = sam3.clicks(sam, pixels, seeds, others=True)
    # The pick is columns 0-2; its person reaches column 3 but is not someone else.
    assert result[1, 0].tolist() == [1, 1, 1, 0, 2, 2, 2, 2]
    assert sam.intervals_seen == [4]
    sam_people = _FakeSam()
    sam3.people(sam_people, pixels)
    assert sam_people.intervals_seen == [1]
    result, _info = sam3.clicks(_FakeSam(), pixels, seeds, others=True, detect=False)
    assert result[1, 0].tolist() == [1, 1, 1, 0, 0, 0, 2, 2]
    assert sam3.clicks(_FakeSam(), pixels, seeds)[0][1, 0].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]


def test_analysis_writes_the_person_map_and_who_appears_when(monkeypatch, tmp_path):
    pytest.importorskip("scipy")
    answer = np.zeros((3, 8, 8), np.uint8)
    answer[:, 1:7, 0:4] = 1  # wide enough to survive the speck cleanup
    answer[2, 1:7, 5:8] = 2
    _jobs, writes = _fake_worker(monkeypatch, tmp_path, answer, {"people": 2, "first_seen": [0, 2]})
    monkeypatch.setattr(pipeline.subject, "SPECK_AREA", 0.0)
    pipeline.subject.run_tracker("plate.####.exr", 1001, 1003, str(tmp_path / "id.####.exr"), [],
                                 comfy_root="c", analyze_key=1002)

    analysis = json.loads((tmp_path / "analysis.json").read_text())
    assert analysis == {"first": 1001, "last": 1003, "key": 1002, "people": 2, "seeds": [[1, 1001], [2, 1003]]}
    ids = writes[str(tmp_path / "id.1003.exr")][pipeline.subject.ID_LAYER]
    assert ids.shape == (8, 16) and ids[4, 3] == 1 and ids[4, 12] == 2 and ids[4, 8] == 0


def test_work_dir_is_a_fresh_plain_folder(tmp_path):
    first = pipeline._work_dir(str(tmp_path), ".alphagen-pending-")
    second = pipeline._work_dir(str(tmp_path), ".alphagen-pending-")
    assert first != second and os.path.basename(first).startswith(".alphagen-pending-")
    with open(os.path.join(first, "frame.npy"), "wb") as handle:
        handle.write(b"x")
    assert os.listdir(first) == ["frame.npy"]
