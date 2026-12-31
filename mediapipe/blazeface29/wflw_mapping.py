"""Proposed WFLW98 -> shared GT26 correspondence, NOT an official exact map.

All public IDs below start at one. Brow centerline coordinates are geometric
approximations between WFLW upper/lower boundaries. The optional native-center
variant uses pupils 97/98 and the midpoint of inner lip centers 91/95. These are
dataset-derived targets, not the previous BlazeFace teacher-center labels.
"""
import numpy as np
from schema import GT_NUMBERS

# Aligned with GT_NUMBERS. These single-point choices are provided for review;
# most brow samples follow the upper outline rather than the 68-point midline.
DIRECT_IDS = [34, 36, 38, 43, 45, 47, 1, 9, 17, 25, 33,
              61, 65, 69, 73, 52, 53, 54, 55, 56, 58, 60, 77, 80, 83, 86]
CENTERLINE_SOURCES = [(34,), (36, 41), (38, 39), (43, 51), (45, 49), (47,)]
SOURCES = CENTERLINE_SOURCES + [(i,) for i in DIRECT_IDS[6:]]


def mapping_rows(include_centers=False):
    rows = []
    for output, (lp, direct, sources) in enumerate(zip(GT_NUMBERS, DIRECT_IDS, SOURCES), 1):
        region = ("eyebrow" if output <= 6 else "jaw" if output <= 11 else
                  "eye_corner" if output <= 15 else "nose_bridge" if output <= 19 else
                  "nose_base" if output <= 22 else "outer_lip")
        rows.append({"output_id_1based": output, "lp68_id_1based": lp,
                     "wflw_direct_id_1based": direct, "wflw_source_ids_1based": list(sources),
                     "weights": [1 / len(sources)] * len(sources), "region": region,
                     "method": "derived_brow_midpoint" if len(sources) == 2 else "selected_native_point",
                     "status": "proposed_semantic_correspondence_not_pixel_equivalence"})
    if include_centers:
        for output, ids, region in [(27, [97], "right_pupil"), (28, [98], "left_pupil"),
                                    (29, [91, 95], "mouth_center")]:
            rows.append({"output_id_1based": output, "lp68_id_1based": None,
                         "wflw_direct_id_1based": ids[0] if len(ids) == 1 else None,
                         "wflw_source_ids_1based": ids, "weights": [1 / len(ids)] * len(ids),
                         "region": region,
                         "method": "native_pupil" if len(ids) == 1 else "derived_inner_lip_midpoint",
                         "status": "dataset_native_centers_v1_not_teacher_equivalent"})
    return rows


def map_wflw26(points, visibility=None, brow_mode="centerline"):
    """Return (26,2) coordinates and (26,) mask in the existing schema order.

    visibility=None means unknown and returns an all-false visibility mask.
    A derived point is considered visible only if BOTH source points are visible.
    This function is not yet connected to prepare.py or any training manifest.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (98, 2) or not np.isfinite(points).all():
        raise ValueError("Expected finite WFLW coordinates with shape (98,2)")
    if brow_mode not in ("centerline", "direct"):
        raise ValueError("brow_mode must be centerline or direct")
    sources = SOURCES if brow_mode == "centerline" else [(i,) for i in DIRECT_IDS]
    mapped = np.stack([points[np.array(ids) - 1].mean(0) for ids in sources])
    if visibility is None:
        return mapped, np.zeros(26, dtype=bool)
    visibility = np.asarray(visibility)
    if visibility.shape != (98,) or visibility.dtype != np.bool_:
        raise ValueError("visibility must be a boolean array of length 98")
    mask = np.array([visibility[np.array(ids) - 1].all() for ids in sources])
    return mapped, mask


def map_wflw29(points, visibility=None, brow_mode="centerline"):
    """26 mapped points + native pupil97/98 + midpoint(inner lip91,95).

    Subject's right/left, not screen right/left. No model inference is used.
    Unknown visibility stays false; coordinates are still available for review.
    """
    first, mask = map_wflw26(points, visibility, brow_mode)
    points = np.asarray(points, dtype=np.float32)
    extra_sources = [(97,), (98,), (91, 95)]
    extra = np.stack([points[np.array(ids)-1].mean(0) for ids in extra_sources])
    extra_mask = (np.zeros(3, dtype=bool) if visibility is None else
                  np.array([np.asarray(visibility)[np.array(ids)-1].all() for ids in extra_sources]))
    return np.concatenate((first, extra)), np.concatenate((mask, extra_mask))
