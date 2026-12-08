"""
Ground-truth-mask oracle via SIMULATOR 3D PROJECTION (no detector, no camera-seg).

The camera segmentation image is misaligned with the RGB in this robosuite build,
so instead we project each task-relevant object's known 3D position into the
agentview image (camera matrix), convention (255-col, row) — verified to land on
the correct object. We keep a coherent object-centric region (disk + distance-decay
halo) around the projected centers.

NOTE: this is an ORACLE (uses privileged sim state) for the gate test
"does scene-aware pruning help?" — it is NOT deployable.

Only the PRIMARY (agentview) camera is scored here; the harness keeps the wrist
tokens identically (random) for both oracle and random, so the comparison isolates
the primary-view effect using only the verified projection.
"""

# --- path bootstrap (auto-added during reorg): make pruning/ subfolders importable ---
import os as _os, sys as _sys
_PRUNE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # .../pruning
for _d in ("lib", "eval", "video", "mlp", "analysis", "viz", "bench"):
    _p = _os.path.join(_PRUNE, _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
# --- end path bootstrap ---

import os
import re
import sys

REPO = os.path.join(os.environ.get("OFT_BASE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "repo")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np

GRID = 16
PATCH = 14
IMG = 256


def parse_obj_of_interest(bddl_path):
    txt = open(bddl_path).read()
    m = re.search(r"\(:obj_of_interest(.*?)\)", txt, re.S)
    return m.group(1).split() if m else []


def obj_body_names(obj_of_interest):
    """obj_of_interest entries -> MuJoCo body names (e.g. akita_black_bowl_1 -> ..._main)."""
    return [o + "_main" for o in obj_of_interest]


def _project(sim, M, p):
    v = M @ np.array([p[0], p[1], p[2], 1.0])
    c, r = v[0] / v[2], v[1] / v[2]
    return 255.0 - c, r   # verified convention: x = 255 - col, y = row


HAND_BODIES = ["robot0_link7", "robot0_right_hand", "gripper0_eef",
               "gripper0_leftfinger", "gripper0_rightfinger", "gripper0_right_gripper"]


def hand_route_score(sim, obj_bodies, cfg, hand_r=15, obj_r=11, line_w=4,
                     camera="agentview", flipx=True, objects_only=False):
    """(256,) score for WHOLE HAND + objects + route(gripper->target->dest), distance-decayed.
    camera: 'agentview' (3rd-person) or 'robot0_eye_in_hand' (wrist).
    flipx: agentview needs x=255-col; set per verified convention for the camera."""
    import cv2
    import robosuite.utils.camera_utils as CU
    from experiments.robot.openvla_utils import prepare_images_for_vla
    from scipy.ndimage import distance_transform_edt
    M = CU.get_camera_transform_matrix(sim, camera, IMG, IMG)
    def proj(bn):
        try:
            p = sim.data.body_xpos[sim.model.body_name2id(bn)]
        except Exception:
            try:                                   # region site (see ORACLE_FIX_REGIONS)
                p = sim.data.site_xpos[sim.model.site_name2id(bn)]
            except Exception:
                return None
        v = M @ np.array([p[0], p[1], p[2], 1.0])
        if abs(v[2]) < 1e-6:
            return None
        c, r = v[0] / v[2], v[1] / v[2]
        if not (np.isfinite(c) and np.isfinite(r)):
            return None
        x = (IMG - 1 - c) if flipx else c
        return (int(round(float(x))), int(round(float(r))))
    m = np.zeros((IMG, IMG), np.uint8)
    in_frame = lambda p: p is not None and (-obj_r <= p[0] < IMG + obj_r) and (-obj_r <= p[1] < IMG + obj_r)
    obj_pts = [p for p in (proj(b) for b in obj_bodies) if in_frame(p)]
    for p in obj_pts:                              # objects (only in-frame -> "seen objects")
        cv2.circle(m, p, obj_r, 1, -1)
    if not objects_only:                           # whole hand + route (3rd-person only)
        for b in HAND_BODIES:
            p = proj(b)
            if p: cv2.circle(m, p, hand_r, 1, -1)
        eef = proj("gripper0_eef")
        chain = [p for p in ([eef] + obj_pts) if p]
        for a, b in zip(chain[:-1], chain[1:]):
            cv2.line(m, a, b, 1, line_w)
    pathpil = prepare_images_for_vla([np.stack([m * 255] * 3, axis=-1).astype(np.uint8)], cfg)[0]
    reg = (np.asarray(pathpil)[:, :, 0] > 40)
    if not reg.any():
        reg[IMG // 2, IMG // 2] = True
    dist = distance_transform_edt(~reg)
    mind = dist.reshape(GRID, PATCH, GRID, PATCH).min(axis=(1, 3))
    return (-mind).reshape(-1).astype(np.float32)


def corridor_primary_score(sim, chain_bodies, cfg):
    """(256,) score = -distance to the action path gripper->target->destination (agentview)."""
    import cv2
    import robosuite.utils.camera_utils as CU
    from experiments.robot.openvla_utils import prepare_images_for_vla
    from scipy.ndimage import distance_transform_edt

    M = CU.get_camera_transform_matrix(sim, "agentview", IMG, IMG)
    pts = []
    for bn in chain_bodies:
        try:
            bid = sim.model.body_name2id(bn)
        except Exception:
            continue
        pts.append(_project(sim, M, sim.data.body_xpos[bid]))
    m = np.zeros((IMG, IMG), np.uint8)
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, 3)
    for p in pts:
        cv2.circle(m, (int(p[0]), int(p[1])), 3, 1, -1)
    pathpil = prepare_images_for_vla([np.stack([m * 255] * 3, axis=-1).astype(np.uint8)], cfg)[0]
    path = (np.asarray(pathpil)[:, :, 0] > 40)
    if not path.any():
        path[IMG // 2, IMG // 2] = True
    dist = distance_transform_edt(~path)
    mind = dist.reshape(GRID, PATCH, GRID, PATCH).min(axis=(1, 3))
    return (-mind).reshape(-1).astype(np.float32)


def primary_score(sim, body_names, cfg, radius=12, tau=2.0):
    """(256,) object-centric per-patch relevance for the agentview camera."""
    import robosuite.utils.camera_utils as CU
    from experiments.robot.openvla_utils import prepare_images_for_vla
    from scipy.ndimage import distance_transform_edt

    M = CU.get_camera_transform_matrix(sim, "agentview", IMG, IMG)
    centers = []
    for bn in body_names:
        try:
            bid = sim.model.body_name2id(bn)
        except Exception:
            continue
        centers.append(_project(sim, M, sim.data.body_xpos[bid]))

    # disk mask around each projected object center, in the get_libero_image 256 frame
    mask = np.zeros((IMG, IMG), dtype=np.uint8)
    yy, xx = np.ogrid[:IMG, :IMG]
    for (x, y) in centers:
        if -30 <= x < IMG + 30 and -30 <= y < IMG + 30:
            mask[(xx - x) ** 2 + (yy - y) ** 2 <= radius * radius] = 1

    # push through the EXACT policy image pipeline (resize 224 + center crop) -> patch grid
    fake = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
    pil = prepare_images_for_vla([fake], cfg)[0]
    cov = (np.asarray(pil)[:, :, 0].astype(np.float32) / 255.0)
    cov16 = cov.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3))

    obj = cov16 > 0.05
    if not obj.any():
        return np.zeros(GRID * GRID, dtype=np.float32)
    dist = distance_transform_edt(~obj)
    halo = np.exp(-dist / tau).astype(np.float32) + cov16.astype(np.float32)  # object-centric, decaying
    return halo.reshape(-1)
