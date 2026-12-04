"""Which MediaPipe landmarks the sign recognizer uses, and how a clip is turned into model input.

Version: v1. Shared by training (Step 6) and the webcam demo (Step 8), so both prepare data
in exactly the same way. Plain numpy only (runs on Mac and Windows without a GPU).

Kaggle `asl-signs` parquet files have 543 rows per frame, always in this order:
face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542 (MediaPipe Holistic).
We keep 95 points: both hands (21 + 21), 13 upper-body pose points and 40 lip points.
Only x and y are used (z from MediaPipe is noisy, and 2D is easier to match on a webcam).
"""
import numpy as np

__version__ = "v1"

N_PER_FRAME = 543
FACE0, LHAND0, POSE0, RHAND0 = 0, 468, 489, 522

# Face-mesh lip points (a common choice in the Kaggle competition). The set is mirror-closed.
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
# Left/right mirror pairs of those lip points (canonical face-mesh symmetry); 0, 13, 14, 17 are on the centre line.
LIP_MIRROR_PAIRS = [(61, 291), (185, 409), (40, 270), (39, 269), (37, 267), (146, 375), (91, 321), (181, 405),
                    (84, 314), (78, 308), (191, 415), (80, 310), (81, 311), (82, 312), (95, 324), (88, 318),
                    (178, 402), (87, 317)]
# Pose: nose, then shoulders, elbows, wrists, pinky, index, thumb (left/right alternating).
POSE = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

# Order of the 95 kept points: left hand, right hand, pose, lips
KEEP = ([LHAND0 + i for i in range(21)] + [RHAND0 + i for i in range(21)]
        + [POSE0 + p for p in POSE] + [FACE0 + f for f in LIPS])
N_POINTS = len(KEEP)          # 95
LH = slice(0, 21)
RH = slice(21, 42)


def mirror_permutation():
    """Index order after a left-right flip: hands swap, pose pairs swap, lip pairs swap."""
    perm = list(range(N_POINTS))
    for i in range(21):
        perm[i], perm[21 + i] = 21 + i, i
    pose_pos = {p: 42 + k for k, p in enumerate(POSE)}
    for a in range(11, 23, 2):                       # (11,12), (13,14), ... (21,22)
        pa, pb = pose_pos[a], pose_pos[a + 1]
        perm[pa], perm[pb] = pb, pa
    lip_pos = {f: 55 + k for k, f in enumerate(LIPS)}
    for a, b in LIP_MIRROR_PAIRS:
        perm[lip_pos[a]], perm[lip_pos[b]] = lip_pos[b], lip_pos[a]
    assert sorted(perm) == list(range(N_POINTS))
    return perm


def frames_from_flat(xy):
    """(n_frames*543, 2) array -> (n_frames, 95, 2) float32; missing points stay NaN."""
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) % N_PER_FRAME:
        raise ValueError(f"{len(xy)} rows is not a multiple of {N_PER_FRAME}")
    return xy.reshape(-1, N_PER_FRAME, 2)[:, KEEP, :]


def read_parquet_xy(path):
    """One Kaggle asl-signs parquet file -> (n_frames, 95, 2) float32."""
    import pandas as pd
    df = pd.read_parquet(path, columns=["x", "y"])
    return frames_from_flat(df.to_numpy())


def resample_index(n_frames, out_len):
    """Frame indices that stretch/shrink a clip of n_frames to out_len frames (same rule in training and demo)."""
    j = np.arange(out_len)
    return np.minimum((j * n_frames) // out_len, n_frames - 1)


def to_model_input(frames, seq_len=64):
    """(n, 95, 2) clip -> x (1, seq_len, 95, 2) float32 with NaN padding, length (1,) int64.

    Clips longer than seq_len are sampled down evenly; shorter clips are kept as they are and padded.
    The model itself does all normalisation, so this is the only preparation the demo needs.
    """
    frames = np.asarray(frames, dtype=np.float32)
    n = len(frames)
    if n == 0:
        raise ValueError("empty clip")
    out_len = min(n, seq_len)
    clip = frames[resample_index(n, out_len)]
    x = np.full((1, seq_len, N_POINTS, 2), np.nan, dtype=np.float32)
    x[0, :out_len] = clip
    return x, np.array([out_len], dtype=np.int64)
