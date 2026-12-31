"""Fixed output order; all dataset numbers here are ONE based."""
GT_NUMBERS = [18, 20, 22, 23, 25, 27, 1, 5, 9, 13, 17,
              37, 40, 43, 46, 28, 29, 30, 31, 32, 34, 36, 49, 52, 55, 58]
POINT_NAMES = [f"LP{n}" for n in GT_NUMBERS] + [
    "teacher_right_eye_center", "teacher_left_eye_center", "teacher_mouth_center"]
SCHEMA = {"version": 1, "count": 29, "names": POINT_NAMES,
          "lp_numbers_1based": GT_NUMBERS, "teacher_indices_0based": [0, 1, 3],
          "units": "original image pixels; x right, y down",
          "visibility": "Unknown unless a separate reviewed mask is supplied",
          "note": "LP1/LP17 are jaw contour endpoints, not ear tragion labels."}

MIXED_SCHEMA = {**SCHEMA, "version": 2,
    "names": POINT_NAMES[:26] + ["right_eye_center", "left_eye_center", "mouth_center"],
    "center_policy": {"300W": "teacher_D0_D1_D3", "300W-LP": "teacher_D0_D1_D3",
                      "AFLW2000": "teacher_D0_D1_D3", "WFLW": "native97_native98_midpoint91_95"},
    "wflw_brows": "centerline_midpoints_as_in_wflw_mapping.py",
    "note": "Mixed supervision: WFLW pupils/lip midpoint differ from teacher centers; LP1/17 are contour endpoints."}

