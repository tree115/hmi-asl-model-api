import numpy as np
import math
import mediapipe as mp
from scipy.spatial.distance import cdist

mp_hands = mp.solutions.hands

from ai.gesturesign_features.features import (
    feature_layout as gesture_feature_layout,
    left_is_dominant,
    mirror_landmarks,
    sequence_features as gesture_sequence_features,
)
from ai.gesturesign_features import landmarks

_V2_BASE_LAYOUT = gesture_feature_layout("hands_pose_lips")
FEATURE_SCHEMA_VERSION_V2 = 2
V2_FEATURE_PROFILE = "palm_canonical_curvature_bounded"
V2_ARM_START = _V2_BASE_LAYOUT.sequence_dim
V2_HANDSHAPE_START = V2_ARM_START + 6
V2_LOCAL_TIPS_START = V2_HANDSHAPE_START + 16
V2_BILATERAL_START = V2_LOCAL_TIPS_START + 20
V2_FACE_START = V2_BILATERAL_START + 4
V2_MASK_START = V2_FACE_START + 40
FEATURE_COUNT_V2 = V2_MASK_START + 6


FINGER_CURVATURE_MIN = 1.0
FINGER_CURVATURE_MAX = 3.0
V2_CURVATURE_COLUMNS = V2_HANDSHAPE_START + np.r_[0:5, 8:13]
_V2_CURVATURE_COLUMNS = V2_CURVATURE_COLUMNS


def bound_v2_curvature(features):
    """Bound legacy curvature columns while retaining the zero missing-value sentinel."""
    curvature = features[..., _V2_CURVATURE_COLUMNS]
    bounded = np.where(
        curvature == 0,
        curvature,
        np.clip(curvature, FINGER_CURVATURE_MIN, FINGER_CURVATURE_MAX),
    )
    if np.array_equal(curvature, bounded):
        return features
    features = features.copy()
    features[..., _V2_CURVATURE_COLUMNS] = bounded
    return features


# biến tọa độ bàn tay thành đặc trưng số -> mô hình nhận dạng
# đặc trưng gồm: hình dạng bàn tay, góc giữa các ngón tay, vị trí của cổ tay và ngón tay, vận tốc của cổ tay


# Get the euclidean distance between two points (x1, y1) and (x2, y2)
# handshape


def get_distance(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def _scale_landmarks_to_pixels(hand_data, pose, image_width, image_height):
    if not np.isfinite(image_width) or image_width <= 0:
        raise ValueError("image_width must be a positive finite number")
    if not np.isfinite(image_height) or image_height <= 0:
        raise ValueError("image_height must be a positive finite number")

    scale = np.array([image_width, image_height], dtype=float)
    hand_data = np.asarray(hand_data, dtype=float).copy()
    pose = np.asarray(pose, dtype=float).copy()
    if hand_data.ndim != 3 or hand_data.shape[2] < 2:
        raise ValueError("hand_data must have shape [T, landmarks, at least 2]")
    if pose.ndim != 3 or pose.shape[2] < 2:
        raise ValueError("pose must have shape [T, landmarks, at least 2]")
    hand_data[:, :, :2] *= scale
    pose[:, :, :2] *= scale
    return hand_data, pose


# https://github.com/nicknochnack/MediaPipePoseEstimation/blob/main/Media%20Pipe%20Pose%20Tutorial.ipynb
def angle_between(start, mid, end):
    start, mid, end = np.array(start), np.array(mid), np.array(end)
    # Compute radians, then convert to angle
    radians = np.arctan2(end[:, 1] - mid[:, 1], end[:, 0] - mid[:, 0]) - np.arctan2(
        start[:, 1] - mid[:, 1], start[:, 0] - mid[:, 0]
    )
    angle = np.abs(radians * 180.0 / np.pi)
    # Rectify angles that are large than 180
    too_large = np.where(angle > 180.0)
    angle[too_large] = 360 - angle[too_large]
    return angle / 180


# https://stackoverflow.com/questions/8905501/extract-upper-or-lower-triangular-part-of-a-numpy-matrix
# https://stackoverflow.com/questions/47877530/calculate-distance-of-2-list-of-points-in-numpy
def calc_hand_distance(hand_data, selection=True):
    hand_data = np.asarray(hand_data, dtype=float)
    if hand_data.ndim != 2 or hand_data.shape[0] < 21 or hand_data.shape[1] < 2:
        raise ValueError("hand_data must have shape [at least 21, at least 2]")

    # Average several wrist-to-palm distances to avoid a single foreshortened axis.
    wrist_ind = mp_hands.HandLandmark.WRIST.value
    palm_indices = [5, 9, 13, 17]
    palm_lengths = np.linalg.norm(
        hand_data[palm_indices, :2] - hand_data[wrist_ind, :2], axis=1
    )
    valid_lengths = palm_lengths[np.isfinite(palm_lengths) & (palm_lengths > 1e-8)]
    if valid_lengths.size == 0:
        point_count = 6 if selection else len(hand_data)
        pair_count = point_count * (point_count - 1) // 2
        return np.full(pair_count, np.nan, dtype=float)
    palm_size = float(np.mean(valid_lengths))
    hand_data = hand_data[:, :2]

    # Then, we select only the hand landmarks we actually want to calculate the distances between
    # These are the landmarks of the handpalm, wrist, and fingertips
    if selection:
        hand_selection = [0, 4, 8, 12, 16, 20]  # [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]
        hand_data = hand_data[hand_selection, :]

    # Computes sqrt((x1-x2)**2 + (y1-y2)**2) for all point pairs, result is N x N matrix
    # We only want the upper triangle because the matrix is symmetrical and diagonal sim. is self-similarity (=1)
    # We normalize by the palm size to make this robust to scaling
    dist_matrix = cdist(hand_data, hand_data) / palm_size
    N = dist_matrix.shape[0]
    return dist_matrix[np.triu_indices(N, k=1)]


def signed_angle_feats(v1, v2, eps=1e-8):
    """Return [T, 2] (cos, sin) for the signed angle from v2 to v1."""
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    if v1.ndim != 2 or v1.shape != v2.shape or v1.shape[1] != 2:
        raise ValueError("v1 and v2 must have matching shape [T, 2]")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")

    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    cross = v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]
    norm = np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]) + eps
    return np.stack([dot / norm, cross / norm], axis=1)


def _hand_orientation_vectors(hand_data):
    hand_data = np.asarray(hand_data, dtype=float)
    if hand_data.ndim != 3 or hand_data.shape[1] <= 17 or hand_data.shape[2] < 2:
        raise ValueError("hand_data must have shape [T, at least 18, at least 2]")

    finger = (
        hand_data[:, landmarks.HAND_MIDDLE_MCP, :2]
        - hand_data[:, landmarks.HAND_WRIST, :2]
    )
    across = hand_data[:, 5, :2] - hand_data[:, 17, :2]
    return hand_data, finger, across


def calc_shoulder_hand_orientation_feats(hand_data, pose, eps=1e-8):
    """Return [T, 4] orientations from hand and pose in a shared image space.

    Inputs must share a coordinate system. Columns are finger (cos, sin), then
    across (cos, sin). This standalone helper leaves the model feature vector
    unchanged.
    """
    hand_data, finger, across = _hand_orientation_vectors(hand_data)
    pose = np.asarray(pose, dtype=float)
    if (
        pose.ndim != 3
        or pose.shape[1] <= landmarks.POSE_RIGHT_SHOULDER
        or pose.shape[2] < 2
    ):
        raise ValueError("pose must have shape [T, at least 13, at least 2]")
    if hand_data.shape[0] != pose.shape[0]:
        raise ValueError("hand_data and pose must contain the same number of frames")

    shoulder = (
        pose[:, landmarks.POSE_RIGHT_SHOULDER, :2]
        - pose[:, landmarks.POSE_LEFT_SHOULDER, :2]
    )
    return np.concatenate(
        [
            signed_angle_feats(finger, shoulder, eps),
            signed_angle_feats(across, shoulder, eps),
        ],
        axis=1,
    )


def calc_palm_orientation_feats(hand_data, eps=1e-8):
    """Return [T, 2]: palm-width/finger-length ratio and their 2D cross-product sign."""
    _, finger, across = _hand_orientation_vectors(hand_data)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")

    finger_length = np.hypot(finger[:, 0], finger[:, 1])
    across_length = np.hypot(across[:, 0], across[:, 1])
    ratio = np.divide(
        across_length,
        finger_length,
        out=np.full_like(across_length, np.nan),
        where=finger_length > eps,
    )
    cross = finger[:, 0] * across[:, 1] - finger[:, 1] * across[:, 0]
    return np.stack([ratio, np.sign(cross)], axis=1)


def calc_orientation_feats(hand_data, pose, eps=1e-8):
    """Return the combined [T, 6] orientation features for one hand."""
    return np.concatenate(
        [
            calc_shoulder_hand_orientation_feats(hand_data, pose, eps),
            calc_palm_orientation_feats(hand_data, eps),
        ],
        axis=1,
    )


def calc_location_feats(hand_data, pose, eps=1e-8):
    """Return [T, 12] wrist/tip coordinates in a shoulder-centered frame.

    The shoulder midpoint is the origin, the left-to-right shoulder vector is
    the x axis, and shoulder width is one unit. Points are ordered wrist,
    thumb, index, middle, ring, and pinky.
    """
    hand_data = np.asarray(hand_data, dtype=float)
    pose = np.asarray(pose, dtype=float)
    if hand_data.ndim != 3 or hand_data.shape[1] <= 20 or hand_data.shape[2] < 2:
        raise ValueError("hand_data must have shape [T, at least 21, at least 2]")
    if (
        pose.ndim != 3
        or pose.shape[1] <= landmarks.POSE_RIGHT_SHOULDER
        or pose.shape[2] < 2
    ):
        raise ValueError("pose must have shape [T, at least 13, at least 2]")
    if hand_data.shape[0] != pose.shape[0]:
        raise ValueError("hand_data and pose must contain the same number of frames")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")

    left = pose[:, landmarks.POSE_LEFT_SHOULDER, :2]
    right = pose[:, landmarks.POSE_RIGHT_SHOULDER, :2]
    shoulder = right - left
    shoulder_width = np.hypot(shoulder[:, 0], shoulder[:, 1])
    valid = (
        np.isfinite(left).all(axis=1)
        & np.isfinite(right).all(axis=1)
        & (shoulder_width > eps)
    )
    x_axis = np.divide(
        shoulder,
        shoulder_width[:, None],
        out=np.full_like(shoulder, np.nan),
        where=valid[:, None],
    )
    y_axis = np.stack([-x_axis[:, 1], x_axis[:, 0]], axis=1)
    origin = (left + right) / 2
    points = hand_data[:, [0, 4, 8, 12, 16, 20], :2]
    relative = points - origin[:, None, :]
    local = np.stack(
        [
            np.sum(relative * x_axis[:, None, :], axis=2),
            np.sum(relative * y_axis[:, None, :], axis=2),
        ],
        axis=2,
    )
    local = np.divide(
        local,
        shoulder_width[:, None, None],
        out=np.full_like(local, np.nan),
        where=valid[:, None, None],
    )
    return local.reshape(hand_data.shape[0], 12)


# Compute the angle of a midpoint between two points
# góc giữa các ngón tay và cổ tay/ tạm thời k dùng đến
# nhược điểm:mất chiều lên/xuống, mất dấu do abs, chia cho 0, không xử lý mirror
def calc_hand_angle_midpoint(hand_data, pose=None):
    """Compute intra-hand angles; ``pose`` remains for existing callers."""
    if pose is not None:
        pose = np.asarray(pose)
        if pose.ndim != 3 or pose.shape[0] != hand_data.shape[0]:
            raise ValueError("pose must have the same number of frames as hand_data")

    # Compute angles within the finger
    # Taking base of finger as start, fingertip as end and a point in-between as the middle
    selection = [[1, 2, 4], [5, 6, 8], [9, 10, 12], [13, 14, 16], [17, 18, 20]]
    angles = []
    for s_1 in selection:
        # Get the beginning, middle and end point
        begin, _, end = s_1
        # With the handpalm, we use the fingertip, finger base and wrist
        s_2 = [0, begin, end]
        # Flipping the hand data so we have it in the form
        # (specific_landmark (e.g. wrist landmark), frame, x and y coords)
        # This is done so we can flatten it into three lists of landmarks
        angle_1 = angle_between(*hand_data[:, s_1].transpose(1, 0, 2))
        angle_2 = angle_between(*hand_data[:, s_2].transpose(1, 0, 2))
        angles.append(angle_1)
        angles.append(angle_2)

    # We do the same with some specific angles taken from the paper "Real-time Dynamic Sign Recognition using MediaPipe"
    specific_angles = [
        [2, 3, 4],
        [5, 6, 7],
        [6, 7, 8],
        [9, 10, 11],
        [10, 11, 12],
        [13, 14, 15],
        [14, 15, 16],
        [17, 18, 19],
        [18, 19, 20],
        [4, 0, 8],
        [8, 0, 20],
        [16, 17, 20],
        [8, 5, 12],
        [4, 5, 20],
        [8, 13, 20],
    ]
    for s in specific_angles:
        angle = angle_between(*hand_data[:, s].transpose(1, 0, 2))
        angles.append(angle)

    return np.array(angles).T


# movement


# tính khoảng các dịch chuyển của cổ tay giữa các frame liên tiếp
# Compute the distance for each frame of the data
def calc_distance_per_frame(hand_data):
    # Loop over the frames in list comprehension, compute distance features for each frame
    distance_per_frame = [calc_hand_distance(np.array(d)) for d in hand_data]
    # hand_data = np.array(hand_data)
    # distance_per_frame = []
    # for frame in range(hand_data.shape[0]):
    #     d = calc_hand_distance(hand_data[frame])
    #     distance_per_frame.append(d)
    return np.array(distance_per_frame)


# Calculate the angles for a hand, for each frame
def calc_angles_per_frame(hand_data, pose):
    hand_data = np.array(hand_data)
    angles = calc_hand_angle_midpoint(hand_data, pose)
    return np.array(angles)  # .reshape(-1, 2)


def calc_handshape_feats(hand_data, pose):
    """Return [T, 40] intra-hand angles and palm-size-normalized distances."""
    hand_data = np.asarray(hand_data, dtype=float)
    pose = np.asarray(pose, dtype=float)
    if hand_data.ndim != 3 or hand_data.shape[1] < 21 or hand_data.shape[2] < 2:
        raise ValueError("hand_data must have shape [T, at least 21, at least 2]")
    if pose.ndim != 3 or pose.shape[1] < 25 or pose.shape[2] < 2:
        raise ValueError("pose must have shape [T, at least 25, at least 2]")
    if hand_data.shape[0] != pose.shape[0]:
        raise ValueError("hand_data and pose must contain the same number of frames")
    if hand_data.shape[0] == 0:
        return np.empty((0, 40), dtype=float)

    hand_xy = hand_data[:, :, :2]
    pose_xy = pose[:, :, :2]
    angles = calc_angles_per_frame(hand_xy, pose_xy)[:, :25]
    distances = calc_distance_per_frame(hand_xy)
    return np.concatenate([angles, distances], axis=1)


# tính vận tốc của cổ tay dựa vào mô hình Pose của Mediapipe (chính xác hơn so với mô hình Hand)
# Compute the velocities of the wrists based on the Mediapipe Pose model (more accurate than Hand model)
def compute_wrist_velocities_from_pose(pose, t1=None, t2=None):
    # Get the wrists from the Pose (more accurate than the Hands wrist landmark)
    l_wrist, r_wrist = pose[:, 15, :], pose[:, 16, :]
    # Compute wrist velocity, NOT removing any NaN-frames (need velocity for each frame for our features)
    wrist_l_vel = compute_wrist_velocity(l_wrist, t1, t2, remove_nan=False)
    wrist_r_vel = compute_wrist_velocity(r_wrist, t1, t2, remove_nan=False)
    return wrist_l_vel, wrist_r_vel


# chuyển động cổ tay dựa vào vị trí của cổ tay trong mỗi khung hình
def compute_wrist_velocity(
    wrist, t1=None, t2=None, remove_nan=False, pad=False, fused_only=True
):
    wrist = np.asarray(wrist, dtype=float)
    if wrist.ndim != 2:
        raise ValueError("wrist must have shape [T, coordinates]")
    if t1 is not None and t2 is not None:
        wrist = wrist[t1:t2, :]
    if remove_nan:
        frames_present = np.flatnonzero(np.isfinite(wrist).all(axis=1))
        wrist = wrist[frames_present, :]

    wrist_velocity = np.diff(wrist, axis=0)
    if pad and len(wrist):
        wrist_velocity = np.concatenate(
            [np.zeros((1, wrist.shape[1]), dtype=float), wrist_velocity], axis=0
        )

    wrist_velocity_fused = np.sqrt(np.sum(wrist_velocity**2, axis=1))

    if fused_only:
        return wrist_velocity_fused
    return np.column_stack([wrist_velocity_fused, wrist_velocity])


def calc_wrist_movement_feats(wrist_locations):
    """Return [T, 3] shoulder-frame wrist speed, horizontal delta, and vertical delta."""
    wrist_locations = np.asarray(wrist_locations, dtype=float)
    if wrist_locations.ndim != 2 or wrist_locations.shape[1] != 2:
        raise ValueError("wrist_locations must have shape [T, 2]")
    if wrist_locations.shape[0] == 0:
        return np.empty((0, 3), dtype=float)
    return compute_wrist_velocity(wrist_locations, pad=True, fused_only=False)


# vận tốc trung bình cho 2 tay
# Computing the average wrist velocity based on the euclidean distance between each time point t and t+1
# This used to be called compute_wrist_velocity
def compute_both_wrist_velocities(landmarks, t1=None, t2=None, remove_nan=False):
    # Compute velocity of both hands
    l_hand = np.array(landmarks["l_hand"])
    r_hand = np.array(landmarks["r_hand"])
    # Pass the wrist of both hands to get their velocities
    wrist_l_vel = compute_wrist_velocity(l_hand[:, 0, :], t1, t2, remove_nan)
    wrist_r_vel = compute_wrist_velocity(r_hand[:, 0, :], t1, t2, remove_nan)

    # Sum the velocity for each frame, average at the end
    wrist_l_vel = np.sum(wrist_l_vel, axis=0) / l_hand.shape[0]
    wrist_r_vel = np.sum(wrist_r_vel, axis=0) / r_hand.shape[0]

    # Also return which hand has more velocity (aka the dominant hand)
    return wrist_l_vel, wrist_r_vel, wrist_l_vel <= wrist_r_vel


def extract_hand_features(hand_data, pose, *, image_width, image_height, eps=1e-8):
    """Combine handshape, orientation, shoulder-relative location, and movement.

    Returns [T, 61] in this order: 25 handshape angles, 15 handshape distances,
    6 orientation features, 12 shoulder-relative wrist/tip coordinates, and 3
    wrist movement features. Inputs are MediaPipe image-normalized landmarks;
    their x/y values are converted to pixels so image aspect ratio is respected.
    """
    hand_data = np.asarray(hand_data, dtype=float)
    pose = np.asarray(pose, dtype=float)
    if (
        hand_data.ndim != 3
        or hand_data.shape[1] < 21
        or hand_data.shape[2] < 2
    ):
        raise ValueError("hand_data must have shape [T, at least 21, at least 2]")
    if pose.ndim != 3 or pose.shape[1] < 25 or pose.shape[2] < 2:
        raise ValueError("pose must have shape [T, at least 25, at least 2]")
    if hand_data.shape[0] != pose.shape[0]:
        raise ValueError("hand_data and pose must contain the same number of frames")

    hand_data, pose = _scale_landmarks_to_pixels(
        hand_data, pose, image_width, image_height
    )

    handshape = calc_handshape_feats(hand_data, pose)
    orientation = calc_orientation_feats(hand_data, pose, eps)
    location = calc_location_feats(hand_data, pose, eps)
    wrist_locations = location.reshape(hand_data.shape[0], 6, 2)[:, 0, :]
    movement = calc_wrist_movement_feats(wrist_locations)
    return np.concatenate([handshape, orientation, location, movement], axis=1)


def detect_signing_handedness(frames):
    """Return the side containing the dominant signing hand in landmark data."""
    return "left" if left_is_dominant(np.asarray(frames, dtype=float)) else "right"


def extract_hand_features_v2(
    frames,
    *,
    image_width,
    image_height,
    duration_seconds,
    eps=1e-8,
    return_validity=False,
    mirror=None,
    handedness=None,
):
    """Extract v2 bilateral, face-relative, arm, and local-hand features.

    ``frames`` is a MediaPipe Holistic [T, 543, >=2] sequence in image-normalized
    coordinates. The result is [T, FEATURE_COUNT_V2], with missing feature
    blocks zero-filled and explicit block-presence flags appended. It contains
    the shared bilateral hand/pose/lip representation, time-based position
    velocity, arm geometry, finger curvature, hand-local fingertips,
    inter-hand distances, and hand-to-face-anchor positions.
    With return_validity, also return a boolean matrix for each measured value.
    """
    frames = np.asarray(frames, dtype=float)
    if frames.ndim != 3 or frames.shape[1] < landmarks.N_POINTS or frames.shape[2] < 2:
        raise ValueError("frames must have shape [T, at least 543, at least 2]")
    if not np.isfinite(image_width) or image_width <= 0:
        raise ValueError("image_width must be a positive finite number")
    if not np.isfinite(image_height) or image_height <= 0:
        raise ValueError("image_height must be a positive finite number")
    if not np.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("duration_seconds must be finite and non-negative")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number")
    if len(frames) > 1 and duration_seconds == 0 and not np.allclose(
        frames[:, :, :2], frames[:1, :, :2], rtol=0.0, atol=eps, equal_nan=True
    ):
        raise ValueError("moving frames require a positive duration_seconds")
    if len(frames) == 0:
        empty = np.empty((0, FEATURE_COUNT_V2), dtype=float)
        return (empty, empty.astype(bool)) if return_validity else empty

    if mirror is not None and not isinstance(mirror, bool):
        raise ValueError("mirror must be a boolean")
    if handedness is not None:
        if not isinstance(handedness, str) or handedness.lower() not in ("left", "right"):
            raise ValueError("handedness must be left or right")
        requested_mirror = handedness.lower() == "left"
        if mirror is not None and mirror != requested_mirror:
            raise ValueError("mirror conflicts with handedness")
        mirror = requested_mirror
    elif mirror is None:
        mirror = detect_signing_handedness(frames) == "left"
    canonical = mirror_landmarks(frames) if mirror else frames.copy()
    base, base_valid = gesture_sequence_features(
        canonical.astype(np.float32),
        "hands_pose_lips",
        return_validity=True,
        canonicalize_hand_rotation=True,
    )
    base = base.astype(float)
    frame_interval = (
        duration_seconds / (len(frames) - 1)
        if len(frames) > 1 and duration_seconds > 0
        else 1.0
    )
    base[:, _V2_BASE_LAYOUT.velocity] /= frame_interval

    pixels = canonical.copy()
    pixels[:, :, :2] *= np.array([image_width, image_height], dtype=float)
    pose = pixels[:, landmarks.POSE_START : landmarks.POSE_START + landmarks.N_POSE, :2]
    left_hand = pixels[
        :, landmarks.LEFT_HAND_START : landmarks.LEFT_HAND_START + landmarks.N_HAND, :2
    ]
    right_hand = pixels[
        :, landmarks.RIGHT_HAND_START : landmarks.RIGHT_HAND_START + landmarks.N_HAND, :2
    ]

    left_shoulder = pose[:, landmarks.POSE_LEFT_SHOULDER]
    right_shoulder = pose[:, landmarks.POSE_RIGHT_SHOULDER]
    shoulder = right_shoulder - left_shoulder
    shoulder_width = np.hypot(shoulder[:, 0], shoulder[:, 1])
    shoulder_valid = (
        np.isfinite(left_shoulder).all(axis=1)
        & np.isfinite(right_shoulder).all(axis=1)
        & (shoulder_width > eps)
    )
    x_axis = np.divide(
        shoulder,
        shoulder_width[:, None],
        out=np.zeros_like(shoulder),
        where=shoulder_valid[:, None],
    )
    y_axis = np.stack([-x_axis[:, 1], x_axis[:, 0]], axis=1)
    arm_features = np.zeros((len(frames), 6), dtype=float)
    arm_masks = np.zeros((len(frames), 2), dtype=float)
    for arm_index, (shoulder_index, elbow_index, wrist_index) in enumerate(
        (
            (
                landmarks.POSE_RIGHT_SHOULDER,
                14,
                landmarks.POSE_RIGHT_WRIST,
            ),
            (
                landmarks.POSE_LEFT_SHOULDER,
                13,
                landmarks.POSE_LEFT_WRIST,
            ),
        )
    ):
        shoulder_point = pose[:, shoulder_index]
        elbow = pose[:, elbow_index]
        wrist = pose[:, wrist_index]
        upper = shoulder_point - elbow
        forearm = wrist - elbow
        upper_length = np.hypot(upper[:, 0], upper[:, 1])
        forearm_length = np.hypot(forearm[:, 0], forearm[:, 1])
        valid = (
            shoulder_valid
            & np.isfinite(shoulder_point).all(axis=1)
            & np.isfinite(elbow).all(axis=1)
            & np.isfinite(wrist).all(axis=1)
            & (upper_length > eps)
            & (forearm_length > eps)
        )
        cosine = np.divide(
            np.sum(upper * forearm, axis=1),
            upper_length * forearm_length,
            out=np.zeros(len(frames), dtype=float),
            where=valid,
        )
        elbow_angle = np.arccos(np.clip(cosine, -1.0, 1.0)) / np.pi
        forearm_unit = np.divide(
            forearm,
            forearm_length[:, None],
            out=np.zeros_like(forearm),
            where=valid[:, None],
        )
        arm_features[:, arm_index * 3] = np.where(valid, elbow_angle, 0.0)
        arm_features[:, arm_index * 3 + 1] = np.sum(forearm_unit * x_axis, axis=1)
        arm_features[:, arm_index * 3 + 2] = np.sum(forearm_unit * y_axis, axis=1)
        arm_masks[:, arm_index] = valid

    hand_shape = np.zeros((len(frames), 16), dtype=float)
    shape_valid = np.zeros_like(hand_shape, dtype=bool)
    local_tips = np.zeros((len(frames), 20), dtype=float)
    hand_masks = np.zeros((len(frames), 2), dtype=float)
    hand_presence = np.zeros((len(frames), 2), dtype=bool)
    hand_points = (right_hand, left_hand)
    finger_chains = (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    )
    for hand_index, hand in enumerate(hand_points):
        wrist = hand[:, 0]
        mcp_indices = np.array([5, 9, 13, 17])
        palm_lengths = np.hypot(
            hand[:, mcp_indices, 0] - wrist[:, None, 0],
            hand[:, mcp_indices, 1] - wrist[:, None, 1],
        )
        palm_size = np.mean(palm_lengths, axis=1)
        x_hand = hand[:, 5] - hand[:, 17]
        x_length = np.hypot(x_hand[:, 0], x_hand[:, 1])
        x_hand = np.divide(
            x_hand,
            x_length[:, None],
            out=np.zeros_like(x_hand),
            where=(x_length > eps)[:, None],
        )
        y_hand = hand[:, 9] - wrist
        y_hand -= np.sum(y_hand * x_hand, axis=1)[:, None] * x_hand
        y_length = np.hypot(y_hand[:, 0], y_hand[:, 1])
        y_hand = np.divide(
            y_hand,
            y_length[:, None],
            out=np.zeros_like(y_hand),
            where=(y_length > eps)[:, None],
        )
        hand_valid = (
            np.isfinite(hand).all(axis=(1, 2))
            & np.isfinite(palm_size)
            & (palm_size > eps)
        )
        local_valid = hand_valid & (x_length > eps) & (y_length > eps)
        for finger_index, chain in enumerate(finger_chains):
            points = hand[:, chain]
            path = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(axis=1)
            direct = np.linalg.norm(points[:, -1] - points[:, 0], axis=1)
            ratio = np.divide(
                path,
                direct,
                out=np.zeros(len(frames), dtype=float),
                where=direct > eps,
            )
            hand_shape[:, hand_index * 8 + finger_index] = np.where(
                hand_valid & (direct > eps),
                np.clip(ratio, FINGER_CURVATURE_MIN, FINGER_CURVATURE_MAX),
                0.0,
            )
            shape_valid[:, hand_index * 8 + finger_index] = hand_valid & (direct > eps)

        for distance_index, mcp_index in enumerate((5, 9, 17), start=5):
            distance = np.linalg.norm(hand[:, 4] - hand[:, mcp_index], axis=1)
            normalized = np.divide(
                distance,
                palm_size,
                out=np.zeros(len(frames), dtype=float),
                where=palm_size > eps,
            )
            hand_shape[:, hand_index * 8 + distance_index] = np.where(
                hand_valid, normalized, 0.0
            )
            shape_valid[:, hand_index * 8 + distance_index] = hand_valid

        tips = hand[:, [4, 8, 12, 16, 20]] - wrist[:, None, :]
        tip_x = np.sum(tips * x_hand[:, None, :], axis=2)
        tip_y = np.sum(tips * y_hand[:, None, :], axis=2)
        local = np.stack([tip_x, tip_y], axis=2) / np.maximum(
            palm_size[:, None, None], eps
        )
        local_tips[:, hand_index * 10 : (hand_index + 1) * 10] = np.where(
            local_valid[:, None], local.reshape(len(frames), 10), 0.0
        )
        hand_masks[:, hand_index] = local_valid
        hand_presence[:, hand_index] = hand_valid

    bilateral = np.zeros((len(frames), 4), dtype=float)
    both_hands_valid = hand_presence.all(axis=1) & shoulder_valid
    wrist_delta = right_hand[:, 0] - left_hand[:, 0]
    middle_delta = right_hand[:, 12] - left_hand[:, 12]
    wrist_local = np.stack(
        [
            np.sum(wrist_delta * x_axis, axis=1),
            np.sum(wrist_delta * y_axis, axis=1),
        ],
        axis=1,
    ) / np.maximum(shoulder_width[:, None], eps)
    bilateral[:, :2] = np.where(both_hands_valid[:, None], wrist_local, 0.0)
    bilateral[:, 2] = np.where(
        both_hands_valid,
        np.linalg.norm(wrist_delta, axis=1) / np.maximum(shoulder_width, eps),
        0.0,
    )
    bilateral[:, 3] = np.where(
        both_hands_valid,
        np.linalg.norm(middle_delta, axis=1) / np.maximum(shoulder_width, eps),
        0.0,
    )

    eyes = (
        pose[:, landmarks.POSE_LEFT_EYE] + pose[:, landmarks.POSE_RIGHT_EYE]
    ) / 2
    mouth = (
        pose[:, landmarks.POSE_LEFT_MOUTH] + pose[:, landmarks.POSE_RIGHT_MOUTH]
    ) / 2
    face = pixels[:, : landmarks.N_FACE, :2]
    face_anchors = np.stack(
        [
            face[:, landmarks.FACE_FOREHEAD],
            face[:, landmarks.FACE_NOSE_TIP],
            eyes,
            mouth,
            face[:, landmarks.FACE_CHIN],
        ],
        axis=1,
    )
    face_features = np.zeros((len(frames), 40), dtype=float)
    anchors_valid = np.isfinite(face_anchors).all(axis=(1, 2)) & shoulder_valid
    face_valid_by_hand = hand_presence & anchors_valid[:, None]
    for hand_index, hand in enumerate(hand_points):
        points = hand[:, [0, 12]]
        relative = points[:, :, None, :] - face_anchors[:, None, :, :]
        projected = np.stack(
            [
                np.sum(relative * x_axis[:, None, None, :], axis=3),
                np.sum(relative * y_axis[:, None, None, :], axis=3),
            ],
            axis=3,
        ) / np.maximum(shoulder_width[:, None, None, None], eps)
        start = hand_index * 20
        face_features[:, start : start + 20] = np.where(
            face_valid_by_hand[:, hand_index, None],
            projected.reshape(len(frames), 20),
            0.0,
        )
    face_valid = face_valid_by_hand.any(axis=1)

    extra_masks = np.column_stack(
        [
            hand_masks,
            arm_masks,
            both_hands_valid.astype(float),
            face_valid.astype(float),
        ]
    )
    features = np.concatenate(
        [
            base,
            arm_features,
            hand_shape,
            local_tips,
            bilateral,
            face_features,
            extra_masks,
        ],
        axis=1,
    )
    if features.shape[1] != FEATURE_COUNT_V2:
        raise RuntimeError(
            f"v2 feature layout mismatch: {features.shape[1]} != {FEATURE_COUNT_V2}"
        )
    values = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if not return_validity:
        return values
    validity = np.column_stack((
        base_valid,
        np.repeat(arm_masks.astype(bool), 3, axis=1),
        shape_valid,
        np.repeat(hand_masks.astype(bool), 10, axis=1),
        np.repeat(both_hands_valid[:, None], 4, axis=1),
        np.repeat(face_valid_by_hand, 20, axis=1),
        np.zeros_like(extra_masks, dtype=bool),
    ))
    return values, validity & np.isfinite(features)


# Feature extraction to represent phonetics as proposed by Stokoe
# Gets distances, angles between the hand lmrks and location of wrist and fingertips
# Together these represent handshape, orientation, location and movement of the sign

# Output: 55 features per frame (25 angles, 15 distances, 2 wrist coordinates,
# 10 fingertip offsets, and 3 velocity values).


# hàm xử lí chính - bao hàm cả location???
def get_wrist_angle_distance(lmrks, key, pose=None):
    lmrk = lmrks[key]  # Get the specified hand

    # Compute distances and angles between hand's landmarks
    angle = calc_angles_per_frame(lmrk, pose)
    dist = np.array(calc_distance_per_frame(lmrk))

    wrist = lmrk[:, 0, :]  # wrist of the landmarks

    # Putting them together for each frame as (angles, distances, wrist)
    features = np.append(angle, dist, axis=1)
    features = np.append(features, wrist, axis=1)

    # Loop over fingertip indices for the middle and ring finger
    for f in [4, 8, 12, 16, 20]:
        # Get their position relative to the wrist, then add to the features
        fingertip = lmrk[:, f, :] - wrist
        features = np.append(features, fingertip, axis=1)

    # Get the velocity and append it as a feature for each frame
    velocity = compute_wrist_velocity(
        wrist, pad=True, fused_only=False
    )  # .reshape(-1,1)
    features = np.append(features, velocity, axis=1)
    # print('{} dist, {} angle, {} wrist, {} velocity'.format(dist.shape, angle.shape, wrist.shape, velocity.shape))

    # Getting the centroid of all the landmarks of the hand
    # centroid = np.mean(lmrk, axis = 1)
    # features = np.append(features, centroid, axis = 1)

    # print('Distance shape', dist.shape)
    # print('Angle shape', angle.shape)
    # print('Wrist loc shape', wrist.shape)
    # print('Velocity shape', velocity.shape)
    # print('Centroid shape', centroid.shape)
    # print('Shoulder shape', shoulder.shape)
    return features
