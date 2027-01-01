"""SAM 3.1 worker, run in ComfyUI's Python with ComfyUI's own SAM 3.1 port.

It only imports numpy, torch and ComfyUI, never the rest of Alpha Gen. Frames come
in as an (N, SIZE, SIZE, 3) uint8 .npy, already in display space and squeezed to
the model's square input; the answer goes out as an (N, SIZE, SIZE) uint8 .npy:
an ID map (0 = nobody, n = object n) for "people", or for "clicks" 1 on the clicked
subjects and, when asked, 2 on the people and excluded areas left out. The caller scales it back to the plate.
"""

import argparse
import json
import os
import sys

SIZE = 1008  # SAM 3.1 input; frames are squeezed to it, so masks come back on this grid
CHECKPOINT = os.path.join("models", "checkpoints", "sam3.1_multiplex_fp16.safetensors")
PERSON = "person"
DETECT_THRESHOLD = 0.5
MAX_PEOPLE = 64  # the tracker's own ceiling


class Frames:
    """uint8 NHWC frames handed to the tracker one slice at a time as float NCHW, so a
    long shot never sits in memory as float."""

    def __init__(self, pixels, reverse=False):
        self.pixels, self.reverse = pixels, reverse
        self.shape = (len(pixels), 3, SIZE, SIZE)

    def __getitem__(self, index):
        import numpy as np
        import torch
        order = np.arange(len(self.pixels))[index]
        if self.reverse:
            order = len(self.pixels) - 1 - order
        # Fancy indexing copies: a reversed one-frame view keeps a negative stride torch refuses.
        return torch.from_numpy(self.pixels[order]).permute(0, 3, 1, 2).float() / 255.0


class Model:
    def __init__(self, comfy_root):
        import comfy.model_management
        import comfy.sd

        self.patcher, self.clip, _vae, _ = comfy.sd.load_checkpoint_guess_config(
            os.path.join(comfy_root, CHECKPOINT), output_vae=False, output_clip=True)
        comfy.model_management.load_model_gpu(self.patcher)
        self.device = comfy.model_management.get_torch_device()
        self.dtype = self.patcher.model.get_dtype()
        self.sam = self.patcher.model.diffusion_model
        self._text = None

    def text(self):
        """("person" embedding, mask) for the detector."""
        import torch
        if self._text is None:
            cond = self.clip.encode_from_tokens_scheduled(self.clip.tokenize(PERSON))[0]
            embedding = cond[0].to(device=self.device, dtype=self.dtype)
            mask = cond[1].get("attention_mask")
            mask = (mask.to(self.device) if mask is not None
                    else torch.ones(embedding.shape[:2], dtype=torch.int64, device=self.device))
            self._text = (embedding, mask)
        return self._text

    def track(self, frames, initial=None, detect=False, detect_interval=1):
        """Per-frame bool masks (N, objects, SIZE, SIZE) on CPU; objects seeded by ``initial``
        (objects, SIZE, SIZE) on frame 0, plus every person the detector finds if ``detect``."""
        import torch
        from comfy.ldm.sam3.tracker import unpack_masks

        result = self.sam.forward_video(
            images=frames,
            initial_masks=None if initial is None else initial[:, None].to(device=self.device, dtype=self.dtype),
            text_prompts=[self.text()] if detect else None, new_det_thresh=DETECT_THRESHOLD,
            max_objects=MAX_PEOPLE if detect else 0, detect_interval=detect_interval,
            target_device=self.device, target_dtype=self.dtype)
        packed = result["packed_masks"]
        if packed is None:
            return torch.zeros((frames.shape[0], 0, SIZE, SIZE), dtype=torch.bool)
        return unpack_masks(packed.to(self.device)).cpu()

    def segment(self, pixel, clicks):
        """Bool (SIZE, SIZE) mask for clicks [(x, y, label)] on one uint8 frame, grown to the
        whole person when an include click lands on someone the detector finds."""
        import torch
        import torch.nn.functional as F

        frame = Frames(pixel[None])[0:1].to(device=self.device, dtype=self.dtype)
        points = {
            "point_coords": torch.tensor([[[x, y] for x, y, _label in clicks]], dtype=self.dtype, device=self.device),
            "point_labels": torch.tensor([[label for _x, _y, label in clicks]], dtype=torch.int32, device=self.device),
        }
        logits = self.sam.forward_segment(frame, point_inputs=points)
        logits = self.sam.forward_segment(frame, mask_inputs=logits)  # one refinement, as ComfyUI's node does
        mask = F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0] > 0

        embedding, text_mask = self.text()
        found = self.sam(frame, text_embeddings=embedding, text_mask=text_mask,
                         threshold=DETECT_THRESHOLD, orig_size=(SIZE, SIZE))
        keep = found["scores"][0].sigmoid() > DETECT_THRESHOLD
        people = found["masks"][0][keep] > 0
        for body in people:
            labels = {label for x, y, label in clicks if body[min(int(y), SIZE - 1), min(int(x), SIZE - 1)]}
            if labels == {1}:
                mask |= body  # a click on a face or a sleeve selects that whole person
            elif labels == {0}:
                mask &= ~body  # an exclude on someone takes all of them out
        return mask.cpu()


def people(model, pixels):
    """ID map of everyone the detector finds over the range, tracked from where they appear.

    Overlaps go to the smaller object, painted last: a person in front is usually the
    smaller mask where two bodies meet."""
    import numpy as np

    masks = model.track(Frames(pixels), detect=True).numpy()
    ids = np.zeros((len(pixels), SIZE, SIZE), np.uint8)
    for index, frame in enumerate(masks):
        for obj in np.argsort(-frame.reshape(len(frame), -1).sum(1)):
            ids[index][frame[obj]] = obj + 1
    seen = masks.reshape(*masks.shape[:2], -1).any(-1)
    first_seen = [int(np.flatnonzero(seen[:, obj])[0]) for obj in range(masks.shape[1]) if seen[:, obj].any()]
    return ids, {"people": int(masks.shape[1]), "first_seen": first_seen}


def intervals(frames, count):
    """For seed frames (sorted), the range of frame indices each one tracks: halfway to its
    neighbours, the first and last reaching the ends of the shot."""
    bounds = [0] + [(a + b + 1) // 2 for a, b in zip(frames, frames[1:])] + [count]
    return [(frame, bounds[i], bounds[i + 1] - 1) for i, frame in enumerate(frames)]


def _track_seeds(model, pixels, seeds):
    """Union of the seeded subjects. seeds: [[subject, frame index, [[x, y, label], ...]], ...]
    in the SIZE grid. Each subject's seeds split the range between them; each seed tracks
    forward and backward over its share, so a later click corrects the frames nearest it."""
    import numpy as np
    import torch

    union = np.zeros((len(pixels), SIZE, SIZE), bool)
    runs = {}
    by_subject = {}
    for subject, frame, points in seeds:
        by_subject.setdefault(subject, {})[frame] = points
    for subject, frames in by_subject.items():
        for frame, low, high in intervals(sorted(frames), len(pixels)):
            runs.setdefault((frame, low, high), []).append(frames[frame])
    for (frame, low, high), groups in sorted(runs.items()):
        initial = torch.stack([model.segment(pixels[frame], points) for points in groups]).float()
        if not initial.any():
            raise ValueError("SAM 3.1 found no subject at the selected point on frame index {}".format(frame))
        forward = model.track(Frames(pixels[frame:high + 1]), initial).any(1).numpy()
        union[frame:high + 1] |= forward
        if low < frame:
            backward = model.track(Frames(pixels[low:frame + 1], reverse=True), initial).any(1).numpy()
            union[low:frame + 1] |= backward[::-1]
    return union


def clicks(model, pixels, seeds, others=False, detect=True):
    """1 where the clicked subjects are. With ``others``, 2 where what must not be kept is:
    what the exclude clicks select, tracked, and (``detect``) every person the detector
    finds who is mostly outside the pick. The cut needs them to tell touching people apart."""
    import numpy as np

    picked = _track_seeds(model, pixels, seeds)
    result = picked.astype(np.uint8)
    if not others:
        return result, {}
    away = np.zeros_like(picked)
    excludes = [[subject, frame, [[x, y, 1] for x, y, label in points if not label]]
                for subject, frame, points in seeds]
    excludes = [seed for seed in excludes if seed[2]]
    if excludes:
        away |= _track_seeds(model, pixels, excludes)
    if detect:
        people = model.track(Frames(pixels), detect=True, detect_interval=4)
        for index in range(len(pixels)):
            for body in people[index].numpy():
                area = body.sum()
                if area and (body & picked[index]).sum() < PICKED_SHARE * area:
                    away[index] |= body
    result[away & ~picked] = 2
    return result, {}


PICKED_SHARE = 0.5  # a detected person at least this much inside the pick is the pick


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alphagen.sam3")
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--job", required=True, help='{"mode": "people"} or {"mode": "clicks", "seeds": [...], "others": bool, "detect": bool}')
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    import numpy as np
    import torch

    job = json.loads(args.job)
    pixels = np.load(args.frames, mmap_mode="r")
    model = Model(args.comfy)
    with torch.inference_mode():
        if job["mode"] == "people":
            result, info = people(model, pixels)
        else:
            result, info = clicks(model, pixels, job["seeds"], job.get("others", False), job.get("detect", True))
    np.save(args.output, result)
    print("ALPHAGEN_SAM3 " + json.dumps(info), flush=True)


BOOTSTRAP = ("import os,sys;sys.path[:0]=[sys.argv[1],sys.argv[2]];os.chdir(sys.argv[1]);del sys.argv[1:3];"
             "from alphagen import sam3;sam3.run()")


def run():
    """Entry point for BOOTSTRAP: ComfyUI's embedded Python ignores PYTHONPATH, and its
    model teardown at interpreter exit only prints noise, so leave without it."""
    import traceback
    code = 0
    try:
        main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
