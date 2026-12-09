"""Face restoration as a step: GFPGAN 1.4 or CodeFormer.

Each frame's faces are found (facexlib's RetinaFace, the detector GFPGAN and
CodeFormer use), each is straightened to the 512 x 512 face the networks
were trained on, rebuilt, and pasted back with a soft mask from a face
parser (facexlib's ParseNet), so only the face changes. The frame size never
changes: put the step after an enlarge, as Photoshop's Super Zoom face
enhancement did.

  strength  how much of the rebuilt face goes back (0-1; 1 all of it)
  fidelity  CodeFormer only: 0 the most rebuilt (prettiest, least like the
            input), 1 the most like the input (0.5 by default)

Licences: both networks are research releases. GFPGAN is Apache-2.0 apart
from parts it notes as derived from NVIDIA's StyleGAN2 and DFDNet
(non-commercial terms); CodeFormer is under S-Lab License 1.0 (use and
redistribution "for non-commercial purpose"). Neither says anything about
the pictures made with it. The detector and parser (facexlib) are MIT.

Faces whose eyes are under 5 pixels apart aren't found, so a face step on
small loop frames often changes nothing.
"""
from __future__ import annotations

import numpy as np
import torch

MODELS = ("gfpgan", "codeformer")
MODEL_IDS = {"gfpgan": "gfpgan-1.4", "codeformer": "codeformer"}   # their ids in the catalog
FACE_SIZE = 512
DETECT_W = 640        # frames are searched for faces at about this width
MIN_SIDE = 256        # the GUI warns below this (shorter side): faces are rarely found in smaller frames


def _imports():
    try:
        import spandrel
        import spandrel_extra_arches
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    except ImportError as e:
        raise RuntimeError("the face step needs facexlib and spandrel_extra_arches: "
                           "pip install -r requirements.txt (or restart faceloop with Update) "
                           f"({e})") from e
    spandrel_extra_arches.install(ignore_duplicates=True)
    return spandrel, FaceRestoreHelper


class FaceRestorer:
    """One network, with the detector and parser beside it. The network runs
    on `device`; finding and pasting faces run on the CPU (small networks,
    and facexlib's maths isn't all ready for Apple's GPU)."""

    def __init__(self, net_path, kind: str, face_dir, device: torch.device):
        spandrel, helper = _imports()
        desc = spandrel.ModelLoader().load_from_file(str(net_path))
        self.net = desc.model.to(device).eval()
        self.kind, self.device = kind, device
        self._helper_cls, self._face_dir = helper, str(face_dir)
        self._helper = None
        self.notes = []            # read into the pass log (ModelManager.take_notes)
        self.last_found = 0        # faces found in the last frame

    def _help(self):
        if self._helper is None:
            self._helper = self._helper_cls(1, face_size=FACE_SIZE, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                            save_ext="png", use_parse=True, device=torch.device("cpu"),
                                            model_rootpath=self._face_dir)
        return self._helper

    @torch.no_grad()
    def _rebuild(self, crop_rgb: np.ndarray, fidelity: float) -> np.ndarray:
        """(512, 512, 3) uint8 face -> rebuilt. The networks take and give
        -1..1 (spandrel hands them 0..1, which turns eyes blue)."""
        x = torch.from_numpy(crop_rgb).permute(2, 0, 1).float()[None].to(self.device) / 255.0
        kw = {"weight": float(fidelity)} if self.kind == "codeformer" else {}
        y = self.net(x * 2 - 1, **kw)
        y = (y[0] if isinstance(y, (tuple, list)) else y).float()
        y = ((y + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return (y * 255).round().astype(np.uint8)

    def restore(self, rgb: np.ndarray, strength: float = 1.0, fidelity: float = 0.5) -> np.ndarray:
        """(H, W, 3) uint8 RGB -> the same with its faces rebuilt (unchanged
        when none is found)."""
        h = self._help()
        h.clean_all()
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        h.read_image(bgr)
        n = h.get_face_landmarks_5(only_center_face=False, resize=DETECT_W, eye_dist_threshold=5)
        self.last_found = n or 0
        if not n:
            return rgb
        h.align_warp_face()
        for crop in h.cropped_faces:
            face = self._rebuild(np.ascontiguousarray(crop[..., ::-1]), fidelity)
            if strength < 1:
                face = (face.astype(np.float32) * strength + crop[..., ::-1].astype(np.float32) * (1 - strength)
                        ).round().clip(0, 255).astype(np.uint8)
            h.add_restored_face(np.ascontiguousarray(face[..., ::-1]))
        h.get_inverse_affine(None)
        out = h.paste_faces_to_input_image(upsample_img=bgr)
        return np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8)[..., ::-1])


def restore_batch(x: torch.Tensor, restorer: FaceRestorer, strength: float, fidelity: float) -> torch.Tensor:
    """(N, 3, H, W) in 0..1 -> the same with faces rebuilt, frame by frame."""
    u8 = (x.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    outs = []
    for a in u8:
        outs.append(restorer.restore(a, strength, fidelity))
        if not getattr(restorer, "last_found", 1):
            note = (f"face step: no face found in a {a.shape[1]}×{a.shape[0]} frame, so it's unchanged. Faces need "
                    f"eyes at least 5 px apart (in practice frames {MIN_SIDE} px or more): put the step after an enlarge")
            notes = getattr(restorer, "notes", None)
            if notes is not None and note not in notes:
                notes.append(note)
    return torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2).to(x.device, torch.float32) / 255.0


def validate(s: dict, where: str) -> None:
    from .recipe import RecipeError
    if s.get("model") not in MODELS:
        raise RecipeError(f"{where}: the face model is gfpgan or codeformer")
    extra = set(s) - {"op", "model", "strength", "fidelity"}
    if extra:
        raise RecipeError(f"{where}: a face step doesn't take {', '.join(sorted(extra))}")
    isnum = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)   # noqa: E731
    for k in ("strength", "fidelity"):
        if k in s and (not isnum(s[k]) or not 0 <= s[k] <= 1):
            raise RecipeError(f"{where}: face {k} must be 0 to 1")
    if "fidelity" in s and s["model"] != "codeformer":
        raise RecipeError(f"{where}: fidelity is CodeFormer's setting")


def describe(s: dict) -> str:
    out = {"gfpgan": "GFPGAN faces", "codeformer": "CodeFormer faces"}[s["model"]]
    if s.get("strength", 1.0) != 1.0:
        out += f" {s['strength']:g}"
    if s["model"] == "codeformer":
        out += f", fidelity {s.get('fidelity', 0.5):g}"
    return out


def slug(s: dict) -> str:
    tag = {"gfpgan": "gfpgan", "codeformer": "cform"}[s["model"]]
    if s.get("strength", 1.0) != 1.0:
        tag += f"s{s['strength']:g}"
    if s["model"] == "codeformer" and s.get("fidelity", 0.5) != 0.5:
        tag += f"w{s['fidelity']:g}"
    return tag.replace(".", "p")
