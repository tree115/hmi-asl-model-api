"""FastAPI boundary for versioned static ASL recognition model adapters."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from errors.jz_coaching import RETRY
from fastapi.exceptions import RequestValidationError
from errors.error_detection_static import (
    FEATURE_COUNT,
    load_templates,
    main as detect_feature_errors,
)
from errors import orientation3d as o3
from features import feature_extraction as fe
from features.descriptors import describe_attempt, reference_finger_states
from feedback.feedback_generation import (
    COMPONENT_TO_GROUP,
    primary_component_results,
    palm_flipped,
    attach_level2_3,
    error_infos_from_detection,
    similar_sign,
)
from feedback.feedback_manager import evaluate_attempt
from feedback.feedback_log import log_feedback
from feedback.history_summary import summarize_history
from feedback.word_feedback import (
    GENERIC_WORD_HINTS,
    SAFE_FALLBACK_HINT,
    WORD_PAIR_HINTS,
    WORD_WRONG_THRESHOLD,
    safe_word_diagnosis,
    word_component_statuses,
    word_error_infos,
    word_fallback_hint,
    word_initial_levels,
    word_key,
    word_severity,
)
from errors.pair_features import pair_features

FEEDBACK_VERSION = "feedback-l1-v6"
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from ai.gesturesign_features import landmarks as lm
from ai.gesturesign import GestureSign, label_key
from ai.onnx_alphabet import OnnxAlphabetClassifier
from errors.error_detection_dynamic import (
    FEATURE_COUNT_V2,
    GROUPS_WITH_DURATION_V2,
    SCHEMA_VERSION_V2,
    _empty_detection,
    detect_errors as detect_dynamic_errors,
    load_templates as load_dynamic_templates,
)
from errors.error_detectionjz import SCHEMA_VERSION as JZ_SCHEMA_VERSION, detect_jz_errors, load_jz_templates
from features.feature_extractionjz import TrackingError, extract_jz_features
from errors.feature_sample import InsufficientHandDataError, make_feature_sample
from errors.confusion import confusion_confirmed
from features.suggestion import recommend_practice

# có chỉnh sửa


# kiểm tra dữ liệu đầu vào
class LandmarkRequest(BaseModel):  # nhận diện tư thế tĩnh
    target_label: str = Field(
        min_length=1, max_length=16
    )  # chữ người dùng đang tập
    landmarks: (
        Annotated[
            list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]],
            Field(min_length=21, max_length=21),
        ]
        | None
    )  # danh sách các landmark
    image_width: int = Field(gt=0, le=8192)
    image_height: int = Field(gt=0, le=8192)
    coordinate_space: Literal["mediapipe_image_normalized_v1"] = (
        "mediapipe_image_normalized_v1"
    )
    mirrored: Literal[False] = False


class Candidate(BaseModel):
    label: str
    score: float


class Frame(BaseModel):  # chuỗi nhiều Frame để nhận diện tư thế động J/Z
    landmark_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    handedness: Literal["Left", "Right"] | None = None
    timestamp_ms: float = Field(ge=0, allow_inf_nan=False)
    landmarks: (
        Annotated[
            list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]],
            Field(min_length=21, max_length=21),
        ]
        | None
    )


class AttemptRequest(BaseModel):  # thông tin lượt tập và danh sách Frame
    client_attempt_id: str = Field(min_length=1, max_length=80)
    target_label: str = Field(min_length=1, max_length=16)
    image_width: int = Field(gt=0, le=8192)
    image_height: int = Field(gt=0, le=8192)
    coordinate_space: Literal["mediapipe_image_normalized_v1"] = (
        "mediapipe_image_normalized_v1"
    )
    mirrored: Literal[False] = False
    frames: list[Frame] = Field(min_length=4, max_length=180)

    @model_validator(mode="after")
    def timestamps(self):
        times = [f.timestamp_ms for f in self.frames]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Frame timestamps must be strictly increasing")
        if not 750 <= times[-1] - times[0] <= 5000:
            raise ValueError("Capture window must span 750..5000 ms")
        return self


class Prediction(BaseModel):
    request_id: str
    model_version: str
    feature_version: str
    status: Literal[
        "recognized", "uncertain", "no_hand", "invalid_landmarks", "unsupported_target"
    ]
    target_label: str
    predicted_label: str | None = None  # chữ dự đoán bởi mô hình
    score: float | None = Field(
        default=None,
        description="Legacy alias of model_confidence; NOT a learner skill score",
    )
    predicted_sign: str | None = None
    model_confidence: float | None = Field(
        default=None,
        description="Classifier output, not a calibrated skill or correctness probability",
    )
    valid: bool = False
    matches_target: bool | None = (
        Field(  # dự đoán khớp với chữ người dùng đang tập
            default=None,
            description="Accepted predicted label matches target; null when assessment is unavailable",
        )
    )
    top3: list[Candidate] = Field(default_factory=list)  # 3 nhãn có điểm cao nhất
    error_type: None = None
    diagnosis_supported: Literal[False] = False
    update_error_history: Literal[False] = False
    processing_ms: float
    recognition_method: str = "static_classifier"
    motion_details: dict | None = None


@lru_cache(maxsize=4)
def _load_jz_reference(path, modified_ns):
    return load_jz_templates(path)


def _jz_feedback(payload, target):
    reliable = [frame.landmarks if frame.landmark_confidence is None or frame.landmark_confidence >= .6
                else None for frame in payload.frames]
    reliable = [hand if hand is None or all(0 <= x <= 1 and 0 <= y <= 1 for x, y, _ in hand)
                else None for hand in reliable]
    if sum(hand is not None for hand in reliable) < .85 * len(reliable):
        return {"status": "retry", "reason": "tracking_error", "message": RETRY,
                "score": None, "learner_feedback": []}
    template_path = os.environ.get("AI_JZ_TEMPLATE_DATA")
    try:
        directory = Path(__file__).resolve().parents[1] / "dataset" / "jz_templates"
        shared = directory / f"jz_templates_sample_v{JZ_SCHEMA_VERSION}.npz"
        planar = directory / f"jz_planar_{target.lower()}.npz"
        path = Path(template_path).resolve() if template_path else (
            planar if planar.is_file() else shared if shared.is_file() else directory / f"jz_template_{target.lower()}_v{JZ_SCHEMA_VERSION}.npz"
        )
        templates = _load_jz_reference(str(path), path.stat().st_mtime_ns)
    except FileNotFoundError:
        return {"status": "unavailable", "reason": "template_file_not_found"}
    except (OSError, ValueError, KeyError):
        return {"status": "unavailable", "reason": "invalid_template"}
    if target not in templates["labels"]:
        return {"status": "unavailable", "reason": "template_target_not_found"}

    hands = {frame.handedness for frame, points in zip(payload.frames, reliable)
             if points is not None and frame.handedness is not None}
    if len(hands) > 1:
        return {"status": "unavailable", "reason": "hand_changed_retry"}

    hand = next(iter(hands), None)
    normalization = templates.get("preprocessing", {}).get("handedness_normalized")
    if normalization and hand is None:
        return {"status": "unavailable", "reason": "handedness_required"}
    try:
        features = extract_jz_features(
            reliable,
            [frame.timestamp_ms for frame in payload.frames],
            label=target,
            image_width=payload.image_width,
            image_height=payload.image_height,
            target_frames=templates["target_frames"],
            handedness=None if normalization is False else hand,
        )
    except TrackingError as exc:
        return {"status": "retry", "reason": "tracking_error", "detail": str(exc),
                "message": RETRY, "score": None, "learner_feedback": []}
    except ValueError:
        return {"status": "retry", "reason": "invalid_landmarks", "message": RETRY,
                "score": None, "learner_feedback": []}
    report = detect_jz_errors(features, target, templates)
    if report.get("learner_feedback") is not None and report["status"] == "ok":
        # Keep internal diagnostic deviations out of the learner-facing API.
        return {"label": target, "status": "ok", "score": report["planar_reference_score"],
                "feedback_mode": "reference_only", "learner_feedback": report["learner_feedback"],
                "quality": report["quality"]}
    return report


class AttemptPrediction(Prediction):
    feedback: dict | None = None
    client_attempt_id: str
    frames_received: int
    frames_usable: int
    accepted_frames: int | None
    winning_votes: int | None
    stability: float | None
    aggregation_policy: str = "experimental_3_accepted_min_75pct_all_frames_v1"


# trong model đã có chuẩn hóa landmark nên nhận từ FE vào đó r landmark được chuẩn hóa
class Engine:  # khởi tạo mô hình nhận diện chữ cái bằng onnx_alphabet
    def __init__(self):
        self.provider = "onnx_alphabet"  # model đã được huấn luyện
        requested = os.environ.get("AI_MODEL_PROVIDER", "onnx_alphabet")
        if requested != self.provider:
            raise RuntimeError("This API-only package supports onnx_alphabet only")
        self.classifier = OnnxAlphabetClassifier(
            threshold=float(os.environ.get("AI_CONFIDENCE_THRESHOLD", "0.5"))
        )
        self.labels = self.classifier.labels
        self.targets = list(self.classifier.supported_targets)
        self.feature_builder = self.classifier.features
        self.feature_version = self.classifier.feature_version
        self.threshold = self.classifier.threshold
        self.version = self.classifier.version + "+motion-v4"
        self.lock = threading.Lock()

    def result(self, target, status, start, **values):
        return Prediction(
            request_id=str(uuid4()),
            model_version=self.version,
            feature_version=self.feature_version,
            target_label=target,
            status=status,
            processing_ms=(time.perf_counter() - start) * 1000,
            predicted_sign=values.get("predicted_label"),
            model_confidence=values.get("score"),
            **values,
        )

    # nhận diện 1 frame tĩnh
    # chuẩn hóa chữ mục tiêu thành chữ hoa và so sánh với chữ dự đoán bởi mô hình
    def classify(self, feature, target, start):
        scores = self.classifier.predict_proba(feature[None])[
            0
        ]  # dự đoán điểm số cho các nhãn
        order = np.argsort(scores)[::-1]
        label = str(self.labels[order[0]])
        score = float(scores[order[0]])
        valid = score >= self.threshold and label in self.targets
        # trả về kết quả dự đoán với thông tin chi tiết về nhãn dự đoán, điểm số, và các nhãn hàng đầu
        return self.result(
            target,
            "recognized" if valid else "uncertain",
            start,
            predicted_label=label,
            score=score,
            valid=valid,
            matches_target=(label == target) if valid else None,
            top3=[
                Candidate(label=str(self.labels[i]), score=float(scores[i]))
                for i in order[:3]
            ],
        )

    def landmarks(self, payload):
        start = time.perf_counter()
        target = payload.target_label.strip().upper()
        # trường hợp ngoại lê khi nhận diện
        if target not in self.targets:
            return self.result(
                target, "unsupported_target", start
            )  # chữ k được hỗ trợ
        if payload.landmarks is None:
            return self.result(target, "no_hand", start)
        try:
            feature = self.feature_builder(
                payload.landmarks, payload.image_width, payload.image_height
            )
        except ValueError:
            return self.result(target, "invalid_landmarks", start)
        with self.lock:
            return self.classify(feature, target, start)

    def attempt(self, payload):  # nhận diện nhiều Frame cho J/Z
        start = time.perf_counter()
        target = payload.target_label.strip().upper()
        total = len(payload.frames)

        def response(status, usable=0, accepted=0, votes=0, feedback=None, **values):
            result = self.result(target, status, start, **values)
            dynamic = result.recognition_method.startswith("trajectory_rules_")
            return AttemptPrediction(
                **result.model_dump(),
                client_attempt_id=payload.client_attempt_id,
                feedback=feedback,
                frames_received=total,
                frames_usable=usable,
                accepted_frames=None if dynamic else accepted,
                winning_votes=None if dynamic else votes,
                stability=None if dynamic else votes / total,
                aggregation_policy=(
                    result.recognition_method
                    if dynamic
                    else "experimental_3_accepted_min_75pct_all_frames_v1"
                ),
            )

        if target in {"J", "Z"} and self.provider == "onnx_alphabet":
            from ai.motion import recognize_motion

            outcome = recognize_motion(payload, self.classifier, self.threshold)
            return response(**outcome, feedback=_jz_feedback(payload, target))
        if target not in self.targets:
            return response("unsupported_target")
        features = []
        for frame in payload.frames:
            if frame.landmarks is not None:
                try:
                    features.append(
                        self.feature_builder(
                            frame.landmarks, payload.image_width, payload.image_height
                        )
                    )
                except ValueError:
                    pass
        if not features:
            return response(
                "no_hand"
                if all(f.landmarks is None for f in payload.frames)
                else "invalid_landmarks"
            )
        with self.lock:
            probabilities = self.classifier.predict_proba(np.asarray(features))
        order = probabilities.argmax(axis=1)
        maxima = probabilities.max(axis=1)
        accepted = (maxima >= self.threshold) & np.isin(
            np.array(self.labels)[order], self.targets
        )
        counts = np.bincount(order[accepted], minlength=len(self.labels))
        winner = int(counts.argmax())
        votes = int(counts[winner])
        if votes == 0:
            return response("uncertain", usable=len(features))
        # Only confidences for the winning accepted label are averaged.
        score = float(maxima[accepted & (order == winner)].mean())
        valid = votes >= 3 and votes / total >= 0.75
        label = str(self.labels[winner])
        means = probabilities.mean(axis=0)
        top = np.argsort(means)[::-1][:3]
        return response(
            "recognized" if valid else "uncertain",
            usable=len(features),
            accepted=int(accepted.sum()),
            votes=votes,
            predicted_label=label,
            score=score,
            valid=valid,
            matches_target=(label == target) if valid else None,
            top3=[
                Candidate(label=str(self.labels[i]), score=float(means[i])) for i in top
            ],
        )


def word_template_key(target):
    """'thank you' / 'THANK-YOU' -> 'THANKYOU', the label stored in word templates."""
    return "".join(ch for ch in str(target).upper() if ch.isalnum())


class DynamicWordError:
    # One template per word: models/word_templates/<WORD>.npz (+ .scoring.json).
    # AI_WORD_ERROR_TEMPLATE_DATA may name another folder, or one multi-label .npz file.
    default_template_path = Path(__file__).resolve().parents[1] / "models" / "word_templates"

    @staticmethod
    def template_dir():
        custom = os.environ.get("AI_WORD_ERROR_TEMPLATE_DATA")
        if custom:
            return Path(custom)
        env_dir = os.environ.get("AI_ERROR_TEMPLATE_DATA")
        if env_dir and Path(env_dir).is_dir():
            return Path(env_dir)
        return DynamicWordError.default_template_path

    @staticmethod
    def template_path(target):
        path = DynamicWordError.template_dir()
        return path / f"{target}.npz" if path.is_dir() else path

    @staticmethod
    @lru_cache(maxsize=32)
    def _load_templates(path, modified_time_ns, scoring_modified_time_ns=None):
        return load_dynamic_templates(path)

    @staticmethod
    def error_detection(
        frames,
        target,
        *,
        fps,
        image_width,
        image_height,
    ):
        target = word_template_key(target)
        try:
            frames = np.asarray(frames, dtype=float)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_landmarks", "message": str(exc)},
            ) from exc
        if (
            frames.ndim != 3
            or frames.shape[1] < lm.N_POINTS
            or frames.shape[2] < 2
        ):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "invalid_landmarks",
                    "message": "frames must have shape [T, at least 543, at least 2]",
                },
            )
        has_hand = any(
            np.isfinite(
                frames[:, start : start + lm.N_HAND, :2]
            ).any()
            for start in (lm.LEFT_HAND_START, lm.RIGHT_HAND_START)
        )
        if not has_hand:
            return _empty_detection(
                GROUPS_WITH_DURATION_V2, np.empty((0, FEATURE_COUNT_V2)), SCHEMA_VERSION_V2, 3
            )

        try:
            # V2 computes one sequence anchor and hand-local features internally.
            # Keep raw landmarks here to avoid applying the anchor twice.
            sample = make_feature_sample(
                frames,
                fps=fps,
                label=target,
                image_width=image_width,
                image_height=image_height,
                schema_version=SCHEMA_VERSION_V2,
                preprocess_options={"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7},
            )
        except InsufficientHandDataError:
            return _empty_detection(
                GROUPS_WITH_DURATION_V2, np.empty((0, FEATURE_COUNT_V2)),
                SCHEMA_VERSION_V2, 3, reason="insufficient_hand_tracking",
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_landmarks", "message": str(exc)},
            ) from exc

        templates = DynamicWordError.templates_for(target)
        try:
            return detect_dynamic_errors(sample, target, templates)
        except KeyError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "template_target_not_found",
                    "message": f"No reference template for target {target!r}.",
                },
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_features", "message": str(exc)},
            ) from exc

    @staticmethod
    def has_template(target):
        return DynamicWordError.template_path(word_template_key(target)).is_file()

    @staticmethod
    def confirm_confusion(frames, target, candidate, *, fps, image_width, image_height):
        """True when the clip fits the classifier's word clearly better than the target.

        Needs a calibrated template for both words; returns None when the check
        cannot be made (no template, too little hand tracking, missing metrics).
        """
        target, candidate = word_template_key(target), word_template_key(candidate)
        if target == candidate or not (
            DynamicWordError.has_template(target) and DynamicWordError.has_template(candidate)
        ):
            return None
        try:
            sample = make_feature_sample(
                np.asarray(frames, dtype=float),
                fps=fps,
                label=target,
                image_width=image_width,
                image_height=image_height,
                schema_version=SCHEMA_VERSION_V2,
                preprocess_options={"max_gap": 8, "motion_threshold": 0.1, "max_missing_ratio": 0.7},
            )
            return confusion_confirmed(
                sample,
                target,
                DynamicWordError.templates_for(target),
                candidate,
                DynamicWordError.templates_for(candidate),
            )
        except (InsufficientHandDataError, ValueError, KeyError, HTTPException):
            return None

    @staticmethod
    def templates_for(target):
        path = DynamicWordError.template_path(target)
        if not path.is_file():
            if DynamicWordError.template_dir().is_dir():
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "template_target_not_found",
                        "message": f"No reference template for target {target!r}.",
                    },
                )
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "template_data_not_found",
                    "message": f"Template file does not exist: {path}",
                },
            )

        try:
            path = path.resolve()
            try:
                scoring_mtime_ns = path.with_suffix(".scoring.json").stat().st_mtime_ns
            except FileNotFoundError:
                scoring_mtime_ns = None
            templates = DynamicWordError._load_templates(
                str(path), path.stat().st_mtime_ns, scoring_mtime_ns
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=500,
                detail={"code": "invalid_template_data", "message": str(exc)},
            ) from exc

        if int(templates.get("schema_version", 1)) != SCHEMA_VERSION_V2:
            raise HTTPException(
                status_code=500,
                detail={
                    "code": "invalid_template_data",
                    "message": "Dynamic landmark error detection requires schema v2 templates.",
                },
            )
        return templates


# sửa thêm 3 hàm dưới đi từ file feature extraction
class Features:
    def feature_extract(payload: LandmarkRequest):
        if payload.landmarks is None:
            return np.full(FEATURE_COUNT, np.nan, dtype=float)
        try:
            normalized_landmarks = fe.preprocess_hand(
                payload.landmarks,
                payload.image_width,
                payload.image_height,
            )
            return fe.extract_static_phonological_features(normalized_landmarks)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_landmarks", "message": str(exc)},
            ) from exc


class Error:
    @staticmethod
    @lru_cache(maxsize=4)
    def _load_templates(path, modified_time_ns):
        return load_templates(path)

    @staticmethod
    def error_detection(features, target, max_deviations=1):
        if not np.isfinite(features).all():
            return {
                "score": None,
                "components": {
                    group: {"score": None, "deviations": []}
                    for group in ("handshape", "orientation", "location")
                },
                "errors": ["no_hand"],
            }

        # Mặc định dùng mẫu chuẩn đi kèm repo; đặt AI_ERROR_TEMPLATE_DATA để thay.
        default_path = Path(__file__).resolve().parents[1] / "data/error_templates.npz"
        template_path = os.environ.get("AI_ERROR_TEMPLATE_DATA") or (
            str(default_path) if default_path.is_file() else None
        )
        if not template_path:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "template_data_unavailable",
                    "message": "Set AI_ERROR_TEMPLATE_DATA to a prebuilt template .npz file.",
                },
            )

        path = Path(template_path)
        if not path.is_file():
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "template_data_not_found",
                    "message": f"Template file does not exist: {path}",
                },
            )

        try:
            templates = Error._load_templates(
                str(path.resolve()), path.stat().st_mtime_ns
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=500,
                detail={"code": "invalid_template_data", "message": str(exc)},
            ) from exc

        try:
            return detect_feature_errors(
                features, target, templates, max_deviations=max_deviations
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "template_target_not_found",
                    "message": f"No reference template for target {target!r}.",
                },
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_features", "message": str(exc)},
            ) from exc


@lru_cache(maxsize=4)
def _load_orientation3d(path, modified_time_ns):
    return o3.load_templates(path)


@lru_cache(maxsize=4)
def _load_skeletons(path):
    with np.load(path, allow_pickle=False) as d:
        landmarks = d["landmarks"]
        return {str(c): landmarks[i] for i, c in enumerate(d["labels"])}


def reference_skeletons():
    """Khung xương mẫu từng chữ (data/reference_skeletons.npz hoặc AI_SKELETON_DATA); {} nếu thiếu.

    Cấp 2 feedback trả khung xương này cho FE vẽ chồng lên tay người học: cổ tay ở gốc,
    đơn vị = chiều dài lòng bàn tay, x,y dùng được ngay (z chỉ là độ sâu tương đối)."""
    default = Path(__file__).resolve().parents[1] / "data/reference_skeletons.npz"
    path = Path(os.environ.get("AI_SKELETON_DATA") or default)
    if not path.is_file():
        return {}
    try:
        return _load_skeletons(str(path.resolve()))
    except (ValueError, KeyError, OSError):
        return {}


def orientation3d_templates():
    """Mẫu hướng 3D (data/orientation3d_templates.npz hoặc AI_ORIENTATION3D_DATA); None nếu thiếu."""
    default = Path(__file__).resolve().parents[1] / "data/orientation3d_templates.npz"
    path = Path(os.environ.get("AI_ORIENTATION3D_DATA") or default)
    if not path.is_file():
        return None
    try:
        return _load_orientation3d(str(path.resolve()), path.stat().st_mtime_ns)
    except (ValueError, KeyError, OSError):
        return None


def feature_templates():
    """Mẫu chuẩn 46 đặc trưng đang dùng; None nếu thiếu (chỉ để mô tả, không báo lỗi)."""
    default = Path(__file__).resolve().parents[1] / "data/error_templates.npz"
    path = Path(os.environ.get("AI_ERROR_TEMPLATE_DATA") or default)
    if not path.is_file():
        return None
    try:
        return Error._load_templates(str(path.resolve()), path.stat().st_mtime_ns)
    except ValueError:
        return None


@asynccontextmanager
async def lifespan(app):  # khởi tạo Engine và cấu hình FastAPI liên quan đến FE
    app.state.engine = Engine()
    app.state.word_engine = GestureSign()
    try:
        reference_word_skeletons()
    except Exception:
        pass
    yield


app = FastAPI(title="ASL Practice AI", version="0.4.0", lifespan=lifespan)


@app.get("/api/v1/ai/jz/capture-guide", response_class=HTMLResponse)
def jz_capture_guide():
    return """<!doctype html><html lang="vi"><meta charset="utf-8">
    <title>Khung quay J/Z</title><style>
    main{max-width:46rem;margin:auto;font:1.2rem system-ui}section{position:relative;background:#222}
    video{display:block;width:100%;aspect-ratio:4/3;object-fit:contain}
    aside{position:absolute;inset:12% 20%;border:3px dashed white;border-radius:1rem}
    </style><main><h1>Khung quay J/Z</h1><p>Đặt camera cố định, chính diện, nền ít chi tiết.
    Giữ cả bàn tay trong khung, cùng góc và khoảng cách như mẫu.</p>
    <section><video autoplay playsinline muted></video><aside></aside></section>
    <button>Bật camera</button><p role="status"></p></main><script>
    document.querySelector('button').onclick=async function(){try{
    document.querySelector('video').srcObject=await navigator.mediaDevices.getUserMedia({video:true});
    this.disabled=true}catch(e){document.querySelector('[role=status]').textContent=
    'Không mở được camera. Hãy kiểm tra quyền camera và dùng HTTPS hoặc localhost.'}}</script></html>"""
origins = os.environ.get(
    "AI_CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[v.strip() for v in origins if v.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Invalid NaN/Infinity inputs must not crash JSON serialization of errors.
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {"loc": list(e["loc"]), "type": e["type"], "msg": e["msg"]}
                for e in exc.errors()
            ]
        },
    )


@app.get("/health")
def health():
    return {
        "status": "ready",
        "model_version": app.state.engine.version,
        "model_provider": app.state.engine.provider,
        "pilot": True,
        "deployment_stage": "experimental",
    }


@app.get("/api/v1/ai/capabilities")
def capabilities():  # trả về thông tin cho FE/BE biết service này hỗ trợ gì
    engine = app.state.engine
    return {  # trả về JSOn gồm
        "supported_targets": engine.targets
        + (["J", "Z"] if engine.provider == "onnx_alphabet" else []),
        "static_targets": engine.targets,
        "dynamic_letter_targets": (
            ["J", "Z"] if engine.provider == "onnx_alphabet" else []
        ),
        "dynamic_letter_method": "experimental_trajectory_rules_v4",
        "dynamic_letter_modes": {
            "J": "handshape_and_pinky_trajectory",
            "Z": "onnx_DZ_handshape_and_filtered_index_trajectory",
        },
        "dynamic_letter_template_feedback": {
            "endpoint": "attempt",
            "response_field": "feedback",
            "targets": ["J", "Z"],
        },
        "dynamic_input_requirements": {
            "endpoint": "attempt",
            "min_frames": 15,
            "max_gap_ms": 250,
            "handedness_required": True,
        },
        "model_output_labels": engine.labels,
        "recognition_scope": (
            "static_and_dynamic_alphabet"
            if engine.provider == "onnx_alphabet"
            else "static_alphabet"
        ),
        "dynamic_word_recognition": True,
        "word_capabilities_endpoint": "/api/v1/ai/words/capabilities",
        "input_types": ["landmarks", "attempt_frames"],
        "coordinate_space": "mediapipe_image_normalized_v1",
        "mirrored": False,
        "feature_version": engine.feature_version,
        "model_version": engine.version,
        "model_provider": engine.provider,
        "confidence_threshold": engine.threshold,
        "deployment_stage": "experimental",
        # các giới hạn như chưa hỗ trợ nhận diện từ, chấm điểm kỹ năng, chẩn đoán lỗi hay xác nhận đã kiểm thử webcam.
        "skill_scoring": False,  # chấm điểm kĩ năng người dùng
        "error_diagnosis": False,  # detect còn thử nghiệm, chưa đủ tin cậy
        "error_detection_endpoint": "/api/v1/ai/errors/detect",
        "adaptive_feedback": True,  # cấp phản hồi theo lịch sử lỗi
        "feedback_endpoint": "/api/v1/ai/feedback",
        "feedback_levels_implemented": [1],  # cấp 2/3 hiện trả text như cấp 1
        "pilot": True,  # phản hồi từ người dùng để cải thiện sản phẩm
        "recommended_for_integration_trial": engine.provider == "onnx_alphabet",
        "webcam_validation_complete": False,  # kiểm tra webcam đã hoàn tất
        "pretrained_adoption_recommended": False,
        "legacy_score_semantics": "classifier confidence, never learner skill score",
    }


# FE gửi landmarks vừa lấy được lên BE thông qua API
@app.post("/api/v1/ai/predict/landmarks", response_model=Prediction)
def landmark_prediction(payload: LandmarkRequest):
    return app.state.engine.landmarks(payload)


def _not_evaluated(status):
    """Kết quả detection khi lượt này không đánh giá được (không tính đúng/sai)."""
    return {
        "status": status,
        "score": None,
        "components": {
            group: {"score": None, "deviations": []}
            for group in ("handshape", "orientation", "location")
        },
        "errors": [status],
    }


def run_error_detection(payload: LandmarkRequest):
    """landmarks -> đặc trưng -> so với mẫu chuẩn. Trả về (chữ mục tiêu, detection)."""
    target = payload.target_label.strip().upper()
    if target not in app.state.engine.targets:  # J/Z và nhãn lạ chưa có mẫu tĩnh
        return target, _not_evaluated("unsupported_target")
    if payload.landmarks is None:
        return target, _not_evaluated("no_hand")
    try:
        features = Features.feature_extract(payload)
    except HTTPException:
        return target, _not_evaluated("invalid_landmarks")
    detection = Error.error_detection(features, target)
    detection.setdefault(
        "status", "no_hand" if detection.get("errors") else "evaluated"
    )
    return target, detection


@app.post("/api/v1/ai/errors/detect", response_model=dict)
def detect_errors(payload: LandmarkRequest):
    target, detection = run_error_detection(payload)
    return {"target_label": target, **detection}


class ComponentHistory(BaseModel):
    """Trạng thái lịch sử của một thành phần (H/L/O/M), do BE lưu và gửi lại."""

    model_config = ConfigDict(extra="forbid")
    level: int | None = Field(default=None, ge=1, le=3)
    wrong_streak: int = Field(default=0, ge=0)
    correct_streak: int = Field(default=0, ge=0)
    total_wrong: int = Field(default=0, ge=0)
    total_correct: int = Field(default=0, ge=0)
    last_result: Literal["wrong", "correct"] | None = None
    needs_review: bool = False
    # Theo dõi thêm (tuần 6). Mặc định cho phép history cũ không có các trường này.
    attempts: int = Field(default=0, ge=0)
    recent: list[Literal["wrong", "correct"]] = Field(default_factory=list, max_length=10)
    last_feedback_level: int | None = Field(default=None, ge=1, le=3)
    feedbacks_shown: int = Field(default=0, ge=0)
    corrections: int = Field(default=0, ge=0)
    fixed_after_level: dict[Literal["1", "2", "3"], int] = Field(default_factory=dict)


class HistorySummaryRow(BaseModel):
    """Một dòng bảng lịch sử lỗi để FE hiển thị."""

    component: Literal["H", "L", "O", "M"]
    error_type: Literal["handshape", "location", "orientation", "movement"]
    name: str
    level: int | None
    wrong_streak: int
    correct_streak: int
    total_wrong: int
    total_correct: int
    attempts: int
    recent: list[Literal["wrong", "correct"]]
    feedbacks_shown: int
    corrections: int
    needs_review: bool
    progress: Literal["no_data", "new_error", "not_improving", "improving", "stable"]
    progress_label: str


class HistorySummaryRequest(BaseModel):
    history: dict[Literal["H", "L", "O", "M"], ComponentHistory] = Field(default_factory=dict)


class HistorySummaryResponse(BaseModel):
    rows: list[HistorySummaryRow]


@app.post("/api/v1/ai/feedback/history-summary", response_model=HistorySummaryResponse)
def history_summary(payload: HistorySummaryRequest):
    """Bảng lịch sử lỗi + đánh giá tiến bộ từ history đã lưu (không chấm lượt mới)."""
    history = {k: v.model_dump() for k, v in payload.history.items()}
    return {"rows": summarize_history(history)}


class FeedbackRequest(AttemptRequest):
    """Cùng body với /predict/attempt, thêm mode + history."""

    mode: Literal["fixed", "adaptive"] = "adaptive"
    history: dict[Literal["H", "L", "O", "M"], ComponentHistory] = Field(
        default_factory=dict,
        description=(
            "Lịch sử của đúng (người học, ký hiệu, phiên) do lượt trước trả về "
            "trong trường history; gửi {} cho lượt đầu tiên của phiên."
        ),
    )
    max_feedbacks: int | None = Field(default=None, ge=1, le=4)


class RecognitionSummary(BaseModel):
    status: Literal[
        "recognized", "uncertain", "no_hand", "invalid_landmarks", "unsupported_target"
    ]
    predicted_label: str | None = None
    matches_target: bool | None = None
    model_confidence: float | None = None
    stability: float | None = None
    model_version: str
    recognition_method: str


class FeedbackItem(BaseModel):
    component: Literal["H", "L", "O", "M"]
    error_type: Literal["handshape", "location", "orientation", "movement"]
    level: int = Field(ge=1, le=3)
    message: str
    hint: str
    hint_source: Literal["deviation", "pair_library", "sign_library", "generic"]
    details: dict | None = None
    visual: dict | None = None
    steps: list | None = None
    highlight_landmarks: list[int] = Field(
        default_factory=list,
        description=(
            "Chỉ số landmark MediaPipe Hands (0-20) trên tay người học nên tô nổi bật: "
            "hình dạng = các ngón được nhắc trong hint, hướng = lòng bàn tay, "
            "vị trí = cổ tay. Rỗng khi hint là gợi ý chung."
        ),
    )


class BackendAttemptError(BaseModel):
    """Đúng schema AttemptErrorItem của BE (POST /api/v1/attempts -> errors[])."""

    type: Literal["handshape", "location", "orientation", "movement"]
    severity: Literal["low", "medium", "high"]
    details: str | None = None


class FeedbackResponse(BaseModel):
    request_id: str
    client_attempt_id: str
    target_label: str
    mode: Literal["fixed", "adaptive"]
    status: Literal["correct", "has_errors", "not_evaluated"]
    reason: str | None = Field(
        default=None,
        description="Khi not_evaluated: uncertain | no_hand | invalid_landmarks | unsupported_target",
    )
    is_correct: bool | None = None
    recognition: RecognitionSummary
    diagnosis_source: Literal[
        "feature_templates", "classifier_only", "none"
    ] = Field(
        description=(
            "feature_templates: thành phần sai lấy từ so sánh đặc trưng với mẫu chuẩn; "
            "classifier_only: chưa so được đặc trưng (J/Z hoặc thiếu mẫu chuẩn), "
            "chỉ biết classifier nhận ra chữ khác"
        )
    )
    results: dict[str, Literal["correct", "wrong"]]
    suppressed_components: list[Literal["H", "L", "O", "M"]] = Field(
        default_factory=list,
        description=(
            "Thành phần mẫu chuẩn cũng thấy lệch nhưng KHÔNG tính là sai, vì chỉ thành phần "
            "lệch nặng nhất được tính (mẫu chuẩn còn báo nhầm). Không cập nhật lịch sử, "
            "không sinh feedback; chỉ để log/phân tích."
        ),
    )
    feedbacks: list[FeedbackItem]
    feedback_level: int | None = Field(
        default=None, description="Cấp của feedback ưu tiên; gửi BE làm client_feedback_level"
    )
    errors: list[BackendAttemptError] = Field(
        description="Gửi nguyên vào errors[] của POST /api/v1/attempts (BE)"
    )
    needs_review: list[str]
    history: dict
    history_summary: list[HistorySummaryRow] = Field(
        description="Bảng lịch sử lỗi theo thành phần sau lượt này (để hiển thị)"
    )
    detection: dict | None = None
    similar_sign: dict | None = Field(
        default=None,
        description=(
            "Khi classifier nhận ra chữ khác đủ chắc: {label, confidence, message}. "
            "message cũng được đặt trước hint của feedback đầu tiên."
        ),
    )
    descriptors: dict | None = Field(
        default=None,
        description=(
            "Mô tả dễ đọc 4 thành phần (không dùng để chấm): learner = tay người học "
            "(ngón duỗi/gập [cái, trỏ, giữa, áp út, út], hướng 3D, vị trí, chuyển động J/Z); "
            "reference = mẫu của chữ mục tiêu; finger_mismatch = các ngón khác mẫu."
        ),
    )
    feedback_version: str = FEEDBACK_VERSION


def _template_hand_frames(payload: AttemptRequest):
    """Landmark từng frame, đã lật về cùng chiều tay với mẫu chuẩn (tay trái -> lật x).

    Đặc trưng hình dạng không đổi khi lật; hướng và vị trí thì có, nên người thuận tay
    trái trước đây bị so ngược chiều với mẫu (làm bằng tay phải)."""
    return [
        None if f.landmarks is None else o3.to_template_hand(f.landmarks, f.handedness)
        for f in payload.frames
    ]


def _median_features(payload: AttemptRequest):
    """Trung vị đặc trưng 46 chiều trên các frame có tay; None nếu không frame nào dùng được."""
    rows = []
    for landmarks in _template_hand_frames(payload):
        if landmarks is None:
            continue
        try:
            normalized = fe.preprocess_hand(
                landmarks, payload.image_width, payload.image_height
            )
            rows.append(fe.extract_static_phonological_features(normalized))
        except ValueError:
            continue
    return np.median(np.asarray(rows), axis=0) if rows else None


def _orientation_3d(payload: AttemptRequest, target):
    """So hướng 3D của lượt thử với mẫu; None nếu thiếu mẫu hoặc không tính được."""
    templates = orientation3d_templates()
    if not templates or target not in templates:
        return None
    axes = o3.attempt_axes(
        [(f.landmarks, f.handedness) for f in payload.frames],
        payload.image_width,
        payload.image_height,
    )
    return None if axes is None else o3.compare(axes, templates[target])


FINGER_KEYS = ("thumb", "index", "middle", "ring", "pinky")


def _descriptors(payload: AttemptRequest, target, dynamic, angle_3d):
    """Mô tả dễ đọc 4 thành phần của người học và của mẫu (để hiển thị/log)."""
    learner = describe_attempt(
        _template_hand_frames(payload),
        payload.image_width,
        payload.image_height,
        timestamps_ms=[f.timestamp_ms for f in payload.frames],
        motion_point={"J": 20, "Z": 8}.get(target, 0),
    )
    if learner is None:
        return None
    if not dynamic:
        # Ký hiệu tĩnh: cổ tay dịch chuyển chỉ là rung tay, không mô tả như chuyển động.
        learner["movement"] = None
    reference = {}
    templates = feature_templates()
    if templates and target in templates:
        reference["handshape"] = reference_finger_states(templates[target][0])
        mine, theirs = learner["handshape"]["vector"], reference["handshape"]["vector"]
        reference["finger_mismatch"] = [
            name for name, a, b in zip(FINGER_KEYS, mine, theirs) if a != b
        ]
    if angle_3d:
        learner["orientation"] = angle_3d["learner"]
        reference["orientation"] = angle_3d["reference"]
    else:
        axes = o3.attempt_axes(
            [(f.landmarks, f.handedness) for f in payload.frames],
            payload.image_width,
            payload.image_height,
        )
        learner["orientation"] = None if axes is None else o3.describe(*axes)
    return {"learner": learner, "reference": reference or None}


def _severity(component, info):
    devs = (info or {}).get("deviations") or []
    z = abs(devs[0].get("z_score", 0)) if devs else 0
    if not devs or z >= 4:
        return "high"
    return "medium" if z >= 3 else "low"


# Ai gọi: FE (phương án B) gọi thay cho /predict/attempt, giữ history theo
# (người học, ký hiệu, phiên), rồi gửi errors + feedback_level sang BE /attempts.
# AI Server không lưu trạng thái giữa các request.
def _jz_diagnostics(payload: FeedbackRequest, recog):
    """J/Z: đủ dữ liệu để biết lượt bị loại ở bước nào và chạy lại offline.

    motion_details = lý do của luật quỹ đạo (hình tay qua cổng chưa, quỹ đạo khớp chưa);
    frame_timing = khoảng cách giữa các khung (AI yêu cầu <= 250 ms, >= 15 khung);
    frames = khung gốc (chưa lật) kèm thời điểm, để phát lại qua /feedback."""
    ts = [f.timestamp_ms for f in payload.frames]
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    return {
        "motion_details": getattr(recog, "motion_details", None),
        "frame_timing": {
            "n_frames": len(ts),
            "span_ms": (ts[-1] - ts[0]) if ts else 0,
            "max_gap_ms": max(gaps) if gaps else None,
            "n_gaps_over_250ms": sum(g > 250 for g in gaps),
            "n_frames_without_hand": sum(f.landmarks is None for f in payload.frames),
        },
        "frames": [
            {"t": f.timestamp_ms, "h": f.handedness, "lm": f.landmarks}
            for f in payload.frames
        ],
        "image_size": [payload.image_width, payload.image_height],
    }


def _feedback_log_record(payload: FeedbackRequest, out: FeedbackResponse, recog=None):
    """Một dòng JSONL (AI_FEEDBACK_LOG): landmark + kết quả để phân tích offline.

    landmark đã về cùng chiều tay với mẫu chuẩn (tay trái được lật x); detection
    được rút gọn (score/strength/số lệch + angle_3d) vì landmark giữ đủ để tính lại."""
    frames = [f for f in _template_hand_frames(payload) if f is not None]
    detection_trimmed = {}
    for group, comp in ((out.detection or {}).get("components") or {}).items():
        trimmed = {
            "score": comp.get("score"),
            "strength": comp.get("strength"),
            "n_deviations": len(comp.get("deviations") or []),
        }
        if comp.get("angle_3d") is not None:
            trimmed["angle_3d"] = {
                "accepted": comp["angle_3d"].get("accepted"),
                "excess": comp["angle_3d"].get("excess"),
            }
        detection_trimmed[group] = trimmed
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": out.request_id,
        "client_attempt_id": out.client_attempt_id,
        "target": out.target_label,
        "mode": out.mode,
        "feedback_version": out.feedback_version,
        "n_frames": len(payload.frames),
        "n_frames_with_hand": len(frames),
        "handedness": payload.frames[0].handedness if payload.frames else None,
        "median_landmarks": np.median(np.stack(frames), 0).tolist() if frames else None,
        "recognition": {
            "status": out.recognition.status,
            "predicted_label": out.recognition.predicted_label,
            "model_confidence": out.recognition.model_confidence,
            "stability": out.recognition.stability,
        },
        "status": out.status,
        "reason": out.reason,
        "is_correct": out.is_correct,
        "diagnosis_source": out.diagnosis_source,
        "results": out.results,
        "suppressed_components": out.suppressed_components,
        "feedback_level": out.feedback_level,
        "feedbacks": [
            {k: getattr(fb, k) for k in ("component", "level", "hint_source", "hint")}
            for fb in out.feedbacks
        ],
        "errors": [e.model_dump() for e in out.errors],
        "history": out.history,
        "detection_trimmed": detection_trimmed,
        **(
            {"jz": _jz_diagnostics(payload, recog)}
            if recog is not None and out.target_label in {"J", "Z"}
            else {}
        ),
    }


@app.post("/api/v1/ai/feedback", response_model=FeedbackResponse)
def feedback(payload: FeedbackRequest):
    engine = app.state.engine
    target = payload.target_label.strip().upper()
    history = {k: v.model_dump() for k, v in payload.history.items()}
    recog = engine.attempt(payload)
    recognition = RecognitionSummary(
        status=recog.status,
        predicted_label=recog.predicted_label,
        matches_target=recog.matches_target,
        model_confidence=recog.model_confidence,
        stability=recog.stability,
        model_version=recog.model_version,
        recognition_method=recog.recognition_method,
    )
    base = {
        "request_id": str(uuid4()),
        "client_attempt_id": payload.client_attempt_id,
        "target_label": target,
        "mode": payload.mode,
        "recognition": recognition,
    }

    # J/Z: hình tay đã qua kiểm tra (classifier thấy I/J hoặc D/Z) nhưng quỹ đạo không khớp
    # -> đây là lỗi CHUYỂN ĐỘNG, chấm sai M kèm gợi ý theo số đo, thay vì bỏ qua lượt.
    motion_details = recog.motion_details or {}
    motion_only_wrong = bool(
        target in {"J", "Z"}
        and recog.status == "uncertain"
        and motion_details.get("handshape_assessed")
        and (motion_details.get("shape_gate_passed") or {}).get(target)
        and motion_details.get("reason")
        in ("motion_or_handshape_not_confirmed", "index_path_not_confirmed")
    )

    # Lượt không chấm được: không tính đúng/sai, không đổi lịch sử (báo cáo 4.2.3).
    if recog.status != "recognized" and not motion_only_wrong:
        out = FeedbackResponse(
            **base, status="not_evaluated", reason=recog.status, is_correct=None,
            diagnosis_source="none", results={}, feedbacks=[], feedback_level=None,
            errors=[], needs_review=[], history=history,
            history_summary=summarize_history(history),
        )
        log_feedback(_feedback_log_record(payload, out, recog))
        return out

    dynamic = target in {"J", "Z"}
    components = ("H", "M") if dynamic else ("H", "O", "L")
    detection = None
    if not dynamic:
        features = _median_features(payload)
        if features is not None:
            try:
                # Lấy mọi đặc trưng lệch để gom gợi ý theo ngón (feedback_generation).
                detection = Error.error_detection(features, target, max_deviations=None)
            except HTTPException:
                # Thiếu/hỏng file mẫu chuẩn hoặc chưa có mẫu cho chữ này:
                # vẫn trả feedback dựa trên classifier thay vì làm hỏng lượt chấm.
                detection = None
    angle_3d = None if dynamic else _orientation_3d(payload, target)
    if detection and not detection.get("errors") and angle_3d:
        # Hướng chấm theo góc 3D (xem primary_component_results), giữ đặc trưng 2D để log.
        detection["components"]["orientation"]["angle_3d"] = angle_3d

    suppressed = []
    if recog.matches_target:
        # Classifier xác nhận đúng chữ: coi mọi thành phần là đúng, bỏ qua các
        # sai lệch đặc trưng (detection hiện còn báo nhầm nhiều).
        component_results = {c: True for c in components}
        source = "feature_templates" if detection else "classifier_only"
        if palm_flipped(angle_3d):
            # Ngoại lệ: classifier không phân biệt lòng/mu bàn tay, nên lật tay hẳn
            # (góc 3D >= PALM_FLIP_DEG) vẫn tính SAI hướng dù classifier ra đúng chữ.
            component_results["O"] = False
            if detection is None or detection.get("errors"):
                # Thiếu mẫu chuẩn đặc trưng: tạo detection tối thiểu để có gợi ý hướng 3D.
                detection = {"components": {"orientation": {
                    "score": 0.0, "deviations": [], "angle_3d": angle_3d,
                }}}
            source = "feature_templates"
    else:
        # Classifier xác nhận sai: mẫu chuẩn chỉ dùng để chọn MỘT thành phần sai
        # nặng nhất; các thành phần lệch khác bị bỏ qua (xem primary_component_results).
        derived, suppressed = primary_component_results(detection)
        if derived and not all(derived.values()):
            component_results, source = derived, "feature_templates"
        else:
            # Classifier nhận ra chữ khác nhưng đặc trưng không chỉ ra thành phần
            # nào: mặc định hình dạng tay (J/Z: chuyển động nếu hình tay đã qua).
            shape_ok = bool(
                dynamic
                and (recog.motion_details or {}).get("handshape_assessed")
                and (recog.motion_details or {}).get("shape_gate_passed", {}).get(target)
            )
            component_results = {"M": False} if shape_ok else {"H": False}
            source, suppressed = "classifier_only", []

    looks_like = (
        None if recog.matches_target
        else similar_sign(
            target,
            recog.predicted_label,
            # J/Z: nhãn chỉ có khi luật quỹ đạo + hình tay cùng khớp, không có độ tin cậy số.
            1.0 if dynamic and recog.model_confidence is None else recog.model_confidence,
        )
    )
    focus = pair_features(target, looks_like["label"]) if looks_like else frozenset()
    if focus and detection and not detection.get("errors"):
        detection["components"]["handshape"]["focus_features"] = sorted(focus)
    # Cặp chữ yếu (PAIR_HINTS): câu cố định theo chữ classifier nhìn thấy, kể cả khi
    # cặp không đủ 2 đặc trưng để có focus_features.
    if looks_like and detection and not detection.get("errors"):
        detection["components"]["handshape"]["similar_label"] = looks_like["label"]
    feedback_detection = detection if source == "feature_templates" else None
    if dynamic:
        # J/Z: số đo quỹ đạo để gợi ý chuyển động cụ thể (movement_hint).
        measurements = ((recog.motion_details or {}).get("measurements") or {}).get(target)
        if measurements:
            feedback_detection = {
                "components": {"movement": {"score": None, "deviations": [], "motion": measurements}}
            }
    out = evaluate_attempt(
        history,
        target,
        feedback_detection,
        mode=payload.mode,
        version="V2" if dynamic else "V1",
        max_feedbacks=payload.max_feedbacks,
        component_results=component_results,
    )
    # Cấp 2: khung xương mẫu; Cấp 3: các bước. Fixed luôn cấp 1 nên không bao giờ có.
    attach_level2_3(out["feedbacks"], target, reference_skeletons())
    infos = error_infos_from_detection(detection) if source == "feature_templates" else {}
    if looks_like and out["feedbacks"]:
        # Đặt "Hình như bạn đang làm chữ X…" trước cách sửa của feedback ưu tiên.
        first = out["feedbacks"][0]
        first["hint"] = f"{looks_like['message']} {first['hint']}"
    feedbacks = [
        FeedbackItem(**fb, error_type=COMPONENT_TO_GROUP[fb["component"]])
        for fb in out["feedbacks"]
    ]
    errors = [
        BackendAttemptError(
            type=fb.error_type,
            severity=_severity(fb.component, infos.get(fb.component)),
            details=f"L{fb.level}: {fb.message} {fb.hint}",
        )
        for fb in feedbacks
    ]
    out_response = FeedbackResponse(
        **base,
        status=out["status"],
        reason=None,
        # Đúng = classifier ra đúng chữ VÀ không thành phần nào bị tính sai (ngoại lệ lật tay).
        is_correct=bool(recog.matches_target) and all(component_results.values()),
        diagnosis_source=source,
        results=out["results"],
        suppressed_components=suppressed,
        feedbacks=feedbacks,
        feedback_level=feedbacks[0].level if feedbacks else None,
        errors=errors,
        needs_review=out["needs_review"],
        history=out["history"],
        history_summary=out["history_summary"],
        detection=detection,
        similar_sign=looks_like,
        descriptors=_descriptors(payload, target, dynamic, angle_3d),
    )
    log_feedback(_feedback_log_record(payload, out_response, recog))
    return out_response


# riêng cho J/Z
@app.post("/api/v1/ai/predict/attempt", response_model=AttemptPrediction)
def attempt_prediction(payload: AttemptRequest):
    return app.state.engine.attempt(payload)


# code thêm
Point = tuple[
    Annotated[FiniteFloat, Field(ge=-100, le=100)],
    Annotated[FiniteFloat, Field(ge=-100, le=100)],
    Annotated[FiniteFloat, Field(ge=-100, le=100)],
]
Hand = Annotated[list[Point | None], Field(min_length=21, max_length=21)]


class WordFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left_hand: Hand | None = None
    right_hand: Hand | None = None
    pose: Annotated[list[Point | None], Field(min_length=33, max_length=33)] | None = (
        None
    )
    face: (
        Annotated[list[Point | None], Field(min_length=468, max_length=468)] | None
    ) = None


class WordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_attempt_id: str = Field(min_length=1, max_length=80)
    target_label: str = Field(min_length=1, max_length=80)
    fps: FiniteFloat = Field(ge=1, le=120)
    coordinate_space: Literal["mediapipe_holistic_image_normalized_v1"] = (
        "mediapipe_holistic_image_normalized_v1"
    )
    mirrored: Literal[False] = False
    frames: list[WordFrame] = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def capture_duration(self):
        if (len(self.frames) - 1) / self.fps > 5.1:
            raise ValueError("Word clip must span at most 5 seconds")
        return self


class WordPrediction(Prediction):
    client_attempt_id: str
    frames_received: int
    frames_usable: int


class WordErrorRequest(WordRequest):
    image_width: int = Field(gt=0, le=8192)
    image_height: int = Field(gt=0, le=8192)


def word_frame_points(frames):
    points = np.full((len(frames), lm.N_POINTS, 3), np.nan, dtype=np.float32)
    for index, frame in enumerate(frames):
        for part, start in lm.TYPE_OFFSETS.items():
            values = getattr(frame, part)
            if values is not None:
                points[index, start:start + lm.TYPE_SIZES[part]] = [
                    point if point is not None else (np.nan, np.nan, np.nan)
                    for point in values
                ]
    return points


@app.post("/api/v1/ai/words/errors")
def word_errors(payload: WordErrorRequest):
    target = payload.target_label.strip().upper()
    detection = DynamicWordError.error_detection(
        word_frame_points(payload.frames), target, fps=payload.fps,
        image_width=payload.image_width, image_height=payload.image_height,
    )
    return jsonable_encoder(
        {"client_attempt_id": payload.client_attempt_id, "target_label": target,
         "error_detection": detection},
        custom_encoder={np.ndarray: lambda a: a.tolist(), np.generic: lambda v: v.item()},
    )


@lru_cache(maxsize=4)
def _load_word_skeletons(directory, signature):
    sequences = {}
    for path in sorted(Path(directory).glob("*.npz")):
        try:
            tpl = load_dynamic_templates(str(path))
        except (OSError, ValueError):
            continue
        if int(tpl.get("schema_version", 1)) != SCHEMA_VERSION_V2:
            continue
        means = np.asarray(tpl["means"], dtype=float)
        if means.ndim != 3 or means.shape[0] < 1 or means.shape[2] < 106:
            continue
        seq = means[0]
        indices = np.linspace(0, len(seq) - 1, min(12, len(seq)), dtype=int)
        other_active = np.abs(seq[:, 42:84]).max(axis=1) > 1e-4
        two_handed = int(other_active.sum()) >= len(seq) // 2
        frames = []
        for t in indices:
            dom = seq[t, 0:42].reshape(21, 2)
            oth = seq[t, 42:84].reshape(21, 2)
            frames.append(
                {
                    "dominant_hand": [[round(float(x), 4), round(float(y), 4)] for x, y in dom],
                    "other_hand": (
                        [[round(float(x), 4), round(float(y), 4)] for x, y in oth]
                        if two_handed and bool(other_active[t])
                        else None
                    ),
                    "shoulders": {
                        "left": [round(float(seq[t, 94]), 4), round(float(seq[t, 95]), 4)],
                        "right": [round(float(seq[t, 96]), 4), round(float(seq[t, 97]), 4)],
                        "nose": [round(float(seq[t, 84]), 4), round(float(seq[t, 85]), 4)],
                    },
                }
            )
        sequences[word_key(path.stem)] = {
            "type": "reference_word_sequence",
            "unit": "shoulder_width",
            "frames": frames,
        }
    return sequences


def reference_word_skeletons():
    """Chuỗi khung xương mẫu 12 frame cho từ động (từ models/word_templates/*.npz)."""
    directory = DynamicWordError.template_dir()
    if not directory.is_dir():
        return {}
    signature = tuple(
        (p.name, p.stat().st_mtime_ns) for p in sorted(directory.glob("*.npz"))
    )
    return _load_word_skeletons(str(directory.resolve()), signature)


@app.get("/api/v1/ai/words/reference/{target_label}")
def word_reference(target_label: str):
    key = word_key(target_label)
    skel = reference_word_skeletons().get(key)
    if skel is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "reference_not_found", "message": f"No reference skeleton for {key!r}."},
        )
    return {"target_label": key, "visual": skel}


@app.get("/api/v1/ai/words/capabilities")
def word_capabilities():
    engine = app.state.word_engine
    tpl_dir = DynamicWordError.template_dir()
    calibrated = (
        sorted(p.stem for p in tpl_dir.glob("*.npz"))
        if tpl_dir.is_dir()
        else []
    )
    return {
        "model_version": engine.meta["version"],
        "feature_version": str(engine.meta["featureVersion"]),
        "supported_targets": [row["label"] for row in engine.labels if row["shipped"]],
        "calibrated_templates": calibrated,
        "word_error_endpoint": "/api/v1/ai/words/errors",
        "word_feedback_endpoint": "/api/v1/ai/words/feedback",
        "coordinate_space": "mediapipe_holistic_image_normalized_v1",
        "mirrored": False,
        "max_duration_ms": 5000,
        "confidence_threshold": engine.meta["calibration"]["notSureBelow"],
    }


class WordFeedbackRequest(WordErrorRequest):
    mode: Literal["fixed", "adaptive"] = "adaptive"
    history: dict[Literal["H", "L", "O", "M"], ComponentHistory] = Field(
        default_factory=dict
    )
    max_feedbacks: int = Field(default=1, ge=1, le=4)


class WordFeedbackResponse(BaseModel):
    request_id: str
    client_attempt_id: str
    target_label: str
    mode: Literal["fixed", "adaptive"]
    status: Literal["correct", "has_errors", "not_evaluated"]
    reason: str | None = None
    is_correct: bool | None = None
    recognition: RecognitionSummary
    diagnosis_source: Literal[
        "dynamic_templates", "safe_fallback", "classifier_only", "none"
    ]
    results: dict[str, Literal["correct", "wrong"]]
    suppressed_components: list[Literal["H", "L", "O", "M"]] = Field(default_factory=list)
    component_statuses: dict[Literal["H", "L", "O", "M"], Literal["ok", "warn", "error"]] | None = None
    feedbacks: list[FeedbackItem]
    feedback_level: int | None = None
    errors: list[BackendAttemptError]
    needs_review: list[str]
    history: dict
    history_summary: list[HistorySummaryRow]
    detection: dict | None = None
    similar_sign: dict | None = None
    practice_suggestion: dict | None = None
    feedback_version: str = FEEDBACK_VERSION


def _word_feedback_log_record(payload: WordFeedbackRequest, out: WordFeedbackResponse):
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": out.request_id,
        "client_attempt_id": out.client_attempt_id,
        "target": out.target_label,
        "mode": out.mode,
        "feedback_version": out.feedback_version,
        "n_frames": len(payload.frames),
        "recognition": {
            "status": out.recognition.status,
            "predicted_label": out.recognition.predicted_label,
            "model_confidence": out.recognition.model_confidence,
        },
        "status": out.status,
        "reason": out.reason,
        "is_correct": out.is_correct,
        "diagnosis_source": out.diagnosis_source,
        "results": out.results,
        "suppressed_components": out.suppressed_components,
        "feedback_level": out.feedback_level,
        "feedbacks": [
            {k: getattr(fb, k) for k in ("component", "level", "hint_source", "hint")}
            for fb in out.feedbacks
        ],
        "errors": [e.model_dump() for e in out.errors],
        "history": out.history,
    }


def _word_looks_like(payload, canonical, display_target, pred_label, pred_score):
    """Say "you are making word X" only when it is very likely true.

    The classifier must be confident. When both words have a calibrated template,
    the clip must also fit X's template clearly better than the target's
    (Tuyền's confusion check). If that check
    disagrees, say nothing; if it cannot measure the clip, trust the classifier.
    """
    if not pred_label or pred_score is None or pred_score < 0.6:
        return None
    confirmed = None
    if DynamicWordError.has_template(canonical) and DynamicWordError.has_template(pred_label):
        confirmed = DynamicWordError.confirm_confusion(
            word_frame_points(payload.frames),
            canonical,
            pred_label,
            fps=payload.fps,
            image_width=payload.image_width,
            image_height=payload.image_height,
        )
        # None = the templates could not judge this clip: keep the classifier rule.
        if confirmed is False:
            return None
    return {
        "label": pred_label,
        "confidence": round(float(pred_score), 3),
        "template_confirmed": confirmed,
        "message": f"Hình như bạn đang làm từ {pred_label}, chưa phải từ {display_target}.",
    }


def _word_failed_streak(history):
    """Unsuccessful attempts in a row for this word.

    An attempt failed when any component was wrong in it. ``wrong_streak`` cannot
    be used: it restarts each time a component's feedback level goes up.
    """
    recents = [
        item.get("recent") or []
        for item in history.values()
        if isinstance(item, dict)
    ]
    recents = [recent for recent in recents if recent]
    if not recents:
        return 0
    streak = 0
    for back in range(1, min(len(recent) for recent in recents) + 1):
        if not any(recent[-back] == "wrong" for recent in recents):
            break
        streak += 1
    return streak


@app.post("/api/v1/ai/words/feedback", response_model=WordFeedbackResponse)
def word_feedback(payload: WordFeedbackRequest):
    engine = app.state.word_engine
    target = engine.targets.get(label_key(payload.target_label))
    canonical = word_key(target or payload.target_label)
    display_target = target or payload.target_label.strip().upper()
    history = {k: v.model_dump() for k, v in payload.history.items()}

    status, _, guesses = (
        ("unsupported_target", 0, [])
        if target is None
        else engine.predict(payload.frames, payload.fps)
    )
    valid = status == "recognized"
    pred_label, pred_score = guesses[0] if valid else (None, None)
    matches_target = (
        (word_key(pred_label) == canonical) if valid and pred_label else None
    )
    recognition = RecognitionSummary(
        status=status,
        predicted_label=pred_label,
        matches_target=matches_target,
        model_confidence=pred_score,
        stability=None,
        model_version=engine.meta["version"],
        recognition_method="gesturesign_onnx",
    )
    base = {
        "request_id": str(uuid4()),
        "client_attempt_id": payload.client_attempt_id,
        "target_label": canonical,
        "mode": payload.mode,
        "recognition": recognition,
    }

    if status != "recognized":
        uncertain_feedbacks = []
        uncertain_source = "none"
        if status == "uncertain" and target is not None:
            n_frames = max(len(payload.frames), 1)
            pose_ratio = sum(1 for f in payload.frames if f.pose is not None) / n_frames
            hand_ratio = sum(
                1 for f in payload.frames if (f.left_hand is not None or f.right_hand is not None)
            ) / n_frames
            if pose_ratio < 0.5 or hand_ratio < 0.4:
                uncertain_feedbacks = [
                    FeedbackItem(
                        component="L",
                        message="AI chưa nhìn rõ đủ người và tay.",
                        hint="Lùi ra một chút để camera thấy rõ cả mặt, vai và bàn tay rồi thử lại nhé.",
                        level=1,
                        error_type="location",
                        hint_source="generic",
                    )
                ]
                uncertain_source = "safe_fallback"
            else:
                detection = None
                try:
                    detection = DynamicWordError.error_detection(
                        word_frame_points(payload.frames),
                        canonical,
                        fps=payload.fps,
                        image_width=payload.image_width,
                        image_height=payload.image_height,
                    )
                except HTTPException:
                    detection = None
                if detection is not None:
                    diag = safe_word_diagnosis(detection, canonical)
                    infos = word_error_infos(detection, canonical)
                    if diag["specific"]:
                        primary = next((c for c, ok in diag["results"].items() if not ok), "M")
                        hint = (
                            (infos.get(primary) or {}).get("word_hint")
                            or GENERIC_WORD_HINTS.get(primary)
                            or SAFE_FALLBACK_HINT
                        )
                        uncertain_feedbacks = [
                            FeedbackItem(
                                component=primary,
                                message="AI chưa nhận ra rõ từ này, nhưng thấy một điểm bạn có thể chỉnh ngay:",
                                hint=hint,
                                level=1,
                                error_type=COMPONENT_TO_GROUP[primary],
                                hint_source="deviation",
                            )
                        ]
                        uncertain_source = "dynamic_templates"
                    else:
                        uncertain_feedbacks = [
                            FeedbackItem(
                                component="M",
                                message="AI chưa nhìn rõ chuyển động của từ này.",
                                hint="Làm động tác rõ ràng, chậm rãi hơn một chút và giữ đủ mặt, vai, tay trong khung nhé.",
                                level=1,
                                error_type="movement",
                                hint_source="generic",
                            )
                        ]
                        uncertain_source = "safe_fallback"
                else:
                    uncertain_feedbacks = [
                        FeedbackItem(
                            component="M",
                            message="AI chưa nhìn rõ chuyển động của từ này.",
                            hint="Làm động tác rõ ràng, chậm rãi hơn một chút và giữ đủ mặt, vai, tay trong khung nhé.",
                            level=1,
                            error_type="movement",
                            hint_source="generic",
                        )
                    ]
                    uncertain_source = "safe_fallback"

        out_resp = WordFeedbackResponse(
            **base,
            status="not_evaluated",
            reason=status,
            is_correct=None,
            diagnosis_source=uncertain_source,
            results={},
            feedbacks=uncertain_feedbacks,
            feedback_level=uncertain_feedbacks[0].level if uncertain_feedbacks else None,
            errors=[],
            needs_review=[],
            history=history,
            history_summary=summarize_history(history),
        )
        log_feedback(_word_feedback_log_record(payload, out_resp))
        return out_resp

    if matches_target:
        # Classifier-first: đã nhận đúng từ -> khen và cập nhật đúng, không bới lỗi nhỏ.
        out = evaluate_attempt(
            history,
            canonical,
            None,
            mode=payload.mode,
            version="V2",
            max_feedbacks=payload.max_feedbacks,
            component_results={c: True for c in ("H", "L", "O", "M")},
            error_infos={},
        )
        out_resp = WordFeedbackResponse(
            **base,
            status=out["status"],
            reason=None,
            is_correct=True,
            diagnosis_source="classifier_only",
            results=out["results"],
            suppressed_components=[],
            feedbacks=[],
            feedback_level=None,
            errors=[],
            needs_review=out["needs_review"],
            history=out["history"],
            history_summary=out["history_summary"],
        )
        log_feedback(_word_feedback_log_record(payload, out_resp))
        return out_resp

    # Classifier nhận sai từ -> chạy detector động + chẩn đoán an toàn.
    detection = None
    try:
        detection = DynamicWordError.error_detection(
            word_frame_points(payload.frames),
            canonical,
            fps=payload.fps,
            image_width=payload.image_width,
            image_height=payload.image_height,
        )
    except HTTPException:
        detection = None

    diag = safe_word_diagnosis(detection, canonical)
    infos = word_error_infos(detection, canonical)
    used_pair_hint = False
    if not diag["specific"]:
        pair_hint = WORD_PAIR_HINTS.get((canonical, word_key(pred_label))) if pred_label else None
        for comp in infos:
            if pair_hint:
                infos[comp]["word_hint"] = pair_hint
                infos[comp]["word_hint_source"] = "pair_library"
                used_pair_hint = True
            else:
                infos[comp]["word_hint"] = word_fallback_hint(comp, canonical, pred_label)
                infos[comp]["word_hint_source"] = diag["safe_hint_source"]
        source = "classifier_only" if detection is None else diag["diagnosis_source"]
    else:
        source = diag["diagnosis_source"]

    looks_like = _word_looks_like(payload, canonical, display_target, pred_label, pred_score)

    initial_levels = word_initial_levels(detection, diag)
    out = evaluate_attempt(
        history,
        canonical,
        detection,
        mode=payload.mode,
        version="V2",
        initial_levels=initial_levels,
        max_feedbacks=payload.max_feedbacks,
        component_results=diag["results"],
        error_infos=infos,
        wrong_threshold=WORD_WRONG_THRESHOLD,
    )
    attach_level2_3(
        out["feedbacks"],
        canonical,
        word_skeletons=reference_word_skeletons(),
    )
    if out["feedbacks"]:
        first = out["feedbacks"][0]
        if first.get("component") == "H" and infos["H"].get("word_highlight_landmarks"):
            first["highlight_landmarks"] = infos["H"]["word_highlight_landmarks"]
        if looks_like and not used_pair_hint:
            first["hint"] = f"{looks_like['message']} {first['hint']}"

    feedbacks = [
        FeedbackItem(**fb, error_type=COMPONENT_TO_GROUP[fb["component"]])
        for fb in out["feedbacks"]
    ]
    errors = [
        BackendAttemptError(
            type=fb.error_type,
            severity=word_severity(infos.get(fb.component)),
            details=f"L{fb.level}: {fb.message} {fb.hint}",
        )
        for fb in feedbacks
    ]
    encoded_detection = (
        jsonable_encoder(
            detection,
            custom_encoder={np.ndarray: lambda a: a.tolist(), np.generic: lambda v: v.item()},
        )
        if detection is not None
        else None
    )
    out_resp = WordFeedbackResponse(
        **base,
        status=out["status"],
        reason=None,
        is_correct=False,
        diagnosis_source=source,
        results=out["results"],
        suppressed_components=diag["suppressed"],
        component_statuses=word_component_statuses(
            detection, feedbacks[0].component if feedbacks else None
        ),
        feedbacks=feedbacks,
        feedback_level=feedbacks[0].level if feedbacks else None,
        errors=errors,
        needs_review=out["needs_review"],
        history=out["history"],
        history_summary=out["history_summary"],
        detection=encoded_detection,
        similar_sign=looks_like,
        practice_suggestion=recommend_practice(canonical, _word_failed_streak(out["history"])),
    )
    log_feedback(_word_feedback_log_record(payload, out_resp))
    return out_resp


@app.post("/api/v1/ai/predict/word", response_model=WordPrediction)
def word_prediction(payload: WordRequest):
    started = time.perf_counter()
    engine = app.state.word_engine
    target = engine.targets.get(label_key(payload.target_label))
    status, usable, guesses = (
        ("unsupported_target", 0, [])
        if target is None
        else engine.predict(payload.frames, payload.fps)
    )
    valid = status == "recognized"
    label, score = guesses[0] if valid else (None, None)
    return WordPrediction(
        request_id=str(uuid4()),
        client_attempt_id=payload.client_attempt_id,
        target_label=target or payload.target_label,
        status=status,
        valid=valid,
        predicted_label=label,
        predicted_sign=label,
        score=score,
        model_confidence=score,
        matches_target=(label == target) if valid else None,
        top3=[Candidate(label=name, score=prob) for name, prob in guesses],
        model_version=engine.meta["version"],
        feature_version=str(engine.meta["featureVersion"]),
        recognition_method="gesturesign_onnx",
        frames_received=len(payload.frames),
        frames_usable=usable,
        processing_ms=(time.perf_counter() - started) * 1000,
    )
