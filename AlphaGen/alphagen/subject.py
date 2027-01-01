"""SAM 3.1 subject prompts and the person map, through ComfyUI's SAM 3.1 port.

The model runs in ComfyUI's Python (alphagen/sam3.py); this side reads the plate,
hands it over squeezed to the model's square input, and writes the answer back
as EXRs at plate size.
"""

import json
import math
import os
import subprocess
import tempfile

from . import sam3

ALPHAGEN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBJECT_LAYER = "subject.alpha"
ID_LAYER = "subjects.id"  # analysis map: 0 = nobody, n = detected person n
OTHERS_LAYER = "subject.others"  # people and excluded areas left out of the pick
SOFTWARE = "Alpha Gen subject selection (SAM 3.1)"
SAM3_FILES = ("comfy/ldm/sam3/detector.py", "comfy/ldm/sam3/tracker.py", "comfy/ldm/sam3/sam.py",
              "comfy/text_encoders/sam3_clip.py")


def normalize_subjects(subjects, first, last, width, height):
    """Validate SAM prompts before starting either model.

    A prompt is [frame, x, y] (its own subject, include) or
    [frame, x, y, subject, include]. Points sharing a subject number are
    clicks on the same object; include=0 marks an area to leave out.
    Returns [frame, x, y, subject, include] lists.
    """
    if subjects is None:
        return None
    if isinstance(subjects, (str, bytes)):
        raise ValueError("Subjects must be a sequence of [frame, x, y] points")

    normalized = []
    try:
        points = list(subjects)
    except TypeError:
        raise ValueError("Subjects must be a sequence of [frame, x, y] points")

    for index, point in enumerate(points, 1):
        if not isinstance(point, (list, tuple)) or len(point) not in (3, 5):
            raise ValueError("Subject {} must contain frame, x, y and optionally subject, include".format(index))
        values = []
        for name, value in zip(("frame", "x", "y", "subject", "include"), point):
            if isinstance(value, (str, bytes)) or (isinstance(value, bool) and name != "include"):
                raise ValueError("Subject {} {} must be a finite number".format(index, name))
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Subject {} {} must be a finite number".format(index, name))
            if not math.isfinite(number):
                raise ValueError("Subject {} {} must be a finite number".format(index, name))
            values.append(number)

        frame_value, x, y = values[:3]
        object_value, include = values[3:] or (index, 1.0)
        frame = int(frame_value)
        if frame != frame_value:
            raise ValueError("Subject {} frame must be an integer".format(index))
        if object_value != int(object_value) or object_value < 1:
            raise ValueError("Subject {} number must be a positive integer".format(index))
        if include not in (0.0, 1.0):
            raise ValueError("Subject {} include must be 0 or 1".format(index))
        if frame < first or frame > last:
            raise ValueError("Subject {} frame {} is outside {}-{}".format(index, frame, first, last))
        if not 0.0 <= x < width or not 0.0 <= y < height:
            raise ValueError(
                "Subject {} point ({}, {}) is outside the {}x{} plate".format(index, x, y, width, height)
            )
        normalized.append([frame, x, y, int(object_value), int(include)])

    for (object_id, frame), clicks in prompt_groups(normalized):
        if not any(label for _x, _y, label in clicks):
            raise ValueError(
                "Subject {} has only exclude points on frame {}; add an include point there".format(object_id, frame)
            )
    return normalized or None


def prompt_groups(subjects):
    """Group normalized prompts into SAM seeds: ((subject, frame), [(x, y, label), ...]), by frame."""
    groups = {}
    for frame, x, y, object_id, include in subjects:
        groups.setdefault((object_id, frame), []).append((x, y, include))
    return sorted(groups.items(), key=lambda item: (item[0][1], item[0][0]))


def comfy_python(comfy_root):
    """ComfyUI's own Python interpreter, or None."""
    candidates = [os.environ.get("ALPHAGEN_COMFY_PYTHON"),
                  os.path.join(comfy_root, ".venv", "bin", "python"),
                  os.path.join(comfy_root, ".venv", "Scripts", "python.exe"),
                  os.path.join(comfy_root, "venv", "bin", "python"),
                  os.path.join(comfy_root, "venv", "Scripts", "python.exe"),
                  # Windows portable build: python_embeded beside the ComfyUI folder
                  os.path.join(os.path.dirname(os.path.abspath(comfy_root)), "python_embeded", "python.exe")]
    return next((path for path in candidates if path and os.path.isfile(path)), None)


def runtime(comfy_root):
    """ComfyUI's Python, once ComfyUI has its SAM 3.1 port and the checkpoint."""
    interpreter = comfy_python(comfy_root)
    if interpreter is None:
        raise RuntimeError("ComfyUI's Python environment not found next to {}".format(comfy_root))
    if not os.path.isfile(os.path.join(comfy_root, SAM3_FILES[1])):
        raise RuntimeError("This ComfyUI has no SAM 3.1 support; update ComfyUI")
    if not os.path.isfile(os.path.join(comfy_root, sam3.CHECKPOINT)):
        raise RuntimeError("SAM 3.1 checkpoint not found: {} (download it with: medratools sam)".format(
            os.path.join(comfy_root, sam3.CHECKPOINT)))
    return interpreter


def cache_fingerprint(comfy_root):
    """Record the SAM 3.1 checkpoint, ComfyUI's port of it, the worker and its Python in Alpha Gen's cache."""
    interpreter = runtime(comfy_root)
    versions = subprocess.run(
        [interpreter, "-c", "import sys,json,torch;print(json.dumps({'python': sys.version.split()[0], "
                            "'torch': torch.__version__}))"],
        check=True, capture_output=True, text=True, timeout=60,
    )
    paths = [os.path.join(comfy_root, name) for name in SAM3_FILES + (sam3.CHECKPOINT,)]
    paths += [interpreter, __file__, sam3.__file__]
    stamps = []
    for path in sorted(set(paths)):
        try:
            info = os.stat(path)
            stamp = [info.st_size, info.st_mtime_ns]
        except OSError:
            stamp = None
        stamps.append([os.path.basename(path), stamp])
    return {"model": "sam3.1", "files": stamps, "environment": json.loads(versions.stdout.strip().splitlines()[-1])}


def _square_frames(input_pattern, frames, path):
    """The plate as display-space uint8, dark frames levelled, squeezed to sam3.SIZE, in an .npy."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    from aitools_engine import imageio

    pixels = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                       shape=(len(frames), sam3.SIZE, sam3.SIZE, 3))
    reference = None
    for index, frame in enumerate(frames):
        plate = imageio.read_frame(imageio.frame_path(input_pattern, frame))
        if reference is None:
            reference = plate
        if (plate.width, plate.height) != (reference.width, reference.height):
            raise ValueError("Source display dimensions changed at frame {}".format(frame))
        rgb = leveled(imageio.to_display(torch.from_numpy(plate.rgb), plate.is_float).clamp(0, 1))
        square = F.interpolate(rgb.permute(2, 0, 1)[None], size=(sam3.SIZE, sam3.SIZE),
                               mode="bilinear", antialias=True, align_corners=False)[0]
        pixels[index] = (square.permute(1, 2, 0).clamp(0, 1) * 255 + 0.5).byte().numpy()
    pixels.flush()
    return reference


def _run_worker(interpreter, comfy_root, arguments, on_poll):
    command = [interpreter, "-c", sam3.BOOTSTRAP, comfy_root, ALPHAGEN_ROOT] + arguments
    process = subprocess.Popen(command, cwd=comfy_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace")
    try:
        while process.poll() is None:
            if on_poll is not None:
                on_poll()
            try:
                output, _ = process.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                continue
        else:
            output, _ = process.communicate()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.communicate()
        raise
    if process.returncode:
        details = (output or "").strip()[-4000:]
        raise RuntimeError("SAM 3.1 subject tracking failed{}".format(
            ":\n" + details if details else " (exit {})".format(process.returncode)
        ))
    for line in reversed((output or "").splitlines()):
        if line.startswith("ALPHAGEN_SAM3 "):
            return json.loads(line[len("ALPHAGEN_SAM3 "):])
    raise RuntimeError("SAM 3.1 worker returned no result")


def _to_plate(square, width, height, nearest):
    """One sam3.SIZE-square answer back on the plate grid: IDs by nearest pixel, a mask bilinear."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    if nearest:
        rows = (np.arange(height) * sam3.SIZE // height)[:, None]
        columns = (np.arange(width) * sam3.SIZE // width)[None, :]
        return square[rows, columns]
    tensor = torch.from_numpy(np.asarray(square, dtype=np.float32))[None, None]
    return F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy()


def run_tracker(input_pattern, first, last, output_pattern, subjects, *, comfy_root, on_poll=None, analyze_key=None,
                others=False, detect=True):
    """Track the clicked subjects into SUBJECT_LAYER, or with ``analyze_key`` everyone the
    detector finds into an ID map (ID_LAYER) with analysis.json beside it.

    ``others`` also writes OTHERS_LAYER: the exclude clicks' areas and, with ``detect``,
    every person the detector finds outside the pick."""
    import numpy as np

    from aitools_engine import imageio

    interpreter = runtime(comfy_root)
    frames = list(range(first, last + 1))
    with tempfile.TemporaryDirectory(prefix="alphagen-sam3-") as directory:
        frames_path = os.path.join(directory, "frames.npy")
        result_path = os.path.join(directory, "result.npy")
        reference = _square_frames(input_pattern, frames, frames_path)
        if analyze_key is None:
            scale_x, scale_y = sam3.SIZE / reference.width, sam3.SIZE / reference.height
            job = {"mode": "clicks", "seeds": [
                [object_id, frame - first, [[x * scale_x, y * scale_y, label] for x, y, label in clicks]]
                for (object_id, frame), clicks in prompt_groups(subjects)]}
            if others:
                job.update(others=True, detect=bool(detect))
        else:
            job = {"mode": "people"}
        info = _run_worker(interpreter, comfy_root, ["--comfy", comfy_root, "--frames", frames_path,
                                                     "--job", json.dumps(job, separators=(",", ":")),
                                                     "--output", result_path], on_poll)
        result = np.load(result_path)

    if analyze_key is None:
        for index, frame in enumerate(frames):
            channels = {SUBJECT_LAYER: _to_plate(result[index] == 1, reference.width, reference.height, nearest=False)}
            if others:
                channels[OTHERS_LAYER] = _to_plate(result[index] == 2, reference.width, reference.height, nearest=False)
            imageio.write_channels(imageio.frame_path(output_pattern, frame), reference, channels, SOFTWARE)
        return

    # SAM drops or swaps a person for single frames; settle those before anyone picks from the map.
    # The cleanup runs on SAM's own grid: plate size adds no detail to it, only time.
    ids = [_fill_person_holes(_clean_ids(square.copy())) for square in result]
    for index, frame in enumerate(frames):
        window = [ids[i] if 0 <= i < len(ids) else None for i in range(index - 2, index + 3)]
        steady = steady_ids(window) if 0 < index < len(ids) - 1 else ids[index]
        steady = _to_plate(steady, reference.width, reference.height, nearest=True)
        imageio.write_channels(imageio.frame_path(output_pattern, frame), reference,
                               {ID_LAYER: steady.astype(np.float32)}, SOFTWARE)
    with open(os.path.join(os.path.dirname(os.path.abspath(output_pattern)), "analysis.json"), "w") as handle:
        json.dump({"first": first, "last": last, "key": analyze_key, "people": info["people"],
                   "seeds": [[number, first + index] for number, index in enumerate(info["first_seen"], 1)]},
                  handle)


def leveled(rgb):
    """Brighten a dark frame (strobe, night) before SAM sees it: in the dark it merges
    people. A gain only, from the 99th percentile, at most LEVEL_GAIN."""
    import torch

    peak = float(torch.quantile(rgb.flatten()[::max(1, rgb.numel() // 1000000)].float(), 0.99))
    return (rgb * min(LEVEL_GAIN, max(1.0, LEVEL_PEAK / max(peak, 1e-6)))).clamp(0.0, 1.0)


def steady_ids(window):
    """The id map of the middle frame of ``window`` (five frames, None past the range end).

    Where the frames on both sides of a one- or two-frame gap agree on a person, a
    different id inside the gap is a tracking blip. Pixels only the gap covers stay:
    that is fast motion.
    """
    before2, before, current, after, after2 = window
    result = current.copy()
    for left, right in ((before, after), (before, after2), (before2, after)):
        if left is not None and right is not None:
            agree = (left == right) & (left > 0) & (result == current)
            result[agree] = left[agree]
    return result


def _clean_ids(ids):
    """Drop the specks and slivers SAM scatters over a neighbour where two people overlap;
    ids is edited in place. The freed pixels go to whoever surrounds them in _fill_person_holes."""
    import numpy as np
    from scipy import ndimage

    radius = max(1, round(SPECK_SIZE * ids.shape[0]))
    disk = np.hypot(*np.ogrid[-radius:radius + 1, -radius:radius + 1]) <= radius
    labels = ids.astype(np.int32)
    for number, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        # Each person only within its own box (plus the opening's reach): a crowd of small people is cheap.
        box = tuple(slice(max(0, axis.start - radius - 1), axis.stop + radius + 1) for axis in box)
        person = labels[box] == number
        solid = ndimage.binary_opening(person, structure=disk)
        parts, count = ndimage.label(solid)
        sizes = ndimage.sum(solid, parts, range(1, count + 1))
        small = np.flatnonzero(sizes < SPECK_AREA * ids.size) + 1
        solid[np.isin(parts, small)] = False
        # The opening also trims real fingers and hair; keep what still joins the solid body.
        keep = ndimage.binary_propagation(solid, mask=person)
        ids[box][person & ~keep] = 0
    return ids


def _fill_person_holes(ids):
    """Give each person the holes fully inside them (a lens, a buckle); ids is edited in place."""
    import numpy as np
    from scipy.ndimage import binary_fill_holes

    from scipy.ndimage import find_objects

    for number, box in enumerate(find_objects(ids.astype(np.int32)), 1):
        if box is not None:
            region = ids[box]
            region[binary_fill_holes(region == number) & (region == 0)] = number
    return ids


LEVEL_PEAK = 0.9  # a dark frame is brightened until its 99th percentile reaches this
LEVEL_GAIN = 4.0
SPECK_SIZE = 0.004  # opening radius, as a fraction of image height
SPECK_AREA = 0.0005  # smaller solid islands of a person are specks, as a fraction of the image
