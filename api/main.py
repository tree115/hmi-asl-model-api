"""FastAPI boundary for versioned static ASL recognition model adapters."""

from contextlib import asynccontextmanager
from functools import lru_cache
import os
import threading
import time
from typing import Annotated, Literal
from uuid import uuid4
from pathlib import Path


from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from errors.jz_coaching import RETRY
from fastapi.exceptions import RequestValidationError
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
    detect_errors,
    load_templates,
)
from errors.error_detectionjz import SCHEMA_VERSION as JZ_SCHEMA_VERSION, detect_jz_errors, load_jz_templates
from features.feature_extractionjz import TrackingError, extract_jz_features
from errors.feature_sample import InsufficientHandDataError, make_feature_sample

# có chỉnh sửa


class LandmarkRequest(BaseModel):
    target_label: str = Field(min_length=1, max_length=16)
    landmarks: (
        Annotated[
            list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]],
            Field(min_length=21, max_length=21),
        ]
        | None
    )
    image_width: int = Field(gt=0, le=8192)
    image_height: int = Field(gt=0, le=8192)
    coordinate_space: Literal["mediapipe_image_normalized_v1"] = (
        "mediapipe_image_normalized_v1"
    )
    mirrored: Literal[False] = False


class Candidate(BaseModel):
    label: str
    score: float


class Frame(BaseModel):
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


class AttemptRequest(BaseModel):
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
    predicted_label: str | None = None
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
    matches_target: bool | None = Field(
        default=None,
        description="Accepted predicted label matches target; null when assessment is unavailable",
    )
    top3: list[Candidate] = Field(default_factory=list)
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


class Engine:
    def __init__(self):
        self.provider = "onnx_alphabet"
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

    def classify(self, feature, target, start):
        scores = self.classifier.predict_proba(feature[None])[0]
        order = np.argsort(scores)[::-1]
        label = str(self.labels[order[0]])
        score = float(scores[order[0]])
        valid = score >= self.threshold and label in self.targets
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
        if target not in self.targets:
            return self.result(target, "unsupported_target", start)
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

    def attempt(self, payload):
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


class Error:
    default_template_path = Path(__file__).resolve().parents[1] / "dataset" / "template_metadata.npz"

    @staticmethod
    @lru_cache(maxsize=4)
    def _load_templates(path, modified_time_ns, scoring_modified_time_ns=None):
        return load_templates(path)

    @staticmethod
    def error_detection(
        frames,
        target,
        *,
        fps,
        image_width,
        image_height,
        prediction=None,
    ):
        target = target.strip().upper()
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
            return {"error_detection": _empty_detection(
                GROUPS_WITH_DURATION_V2, np.empty((0, FEATURE_COUNT_V2)), SCHEMA_VERSION_V2, 3
            )}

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
            return {"error_detection": _empty_detection(
                GROUPS_WITH_DURATION_V2, np.empty((0, FEATURE_COUNT_V2)),
                SCHEMA_VERSION_V2, 3, reason="insufficient_hand_tracking",
            )}
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_landmarks", "message": str(exc)},
            ) from exc

        path = Path(os.environ.get("AI_ERROR_TEMPLATE_DATA") or Error.default_template_path)
        if not path.is_file():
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
            templates = Error._load_templates(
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

        try:
            from errors.confusion import detect_with_confusion

            return detect_with_confusion(sample, target, templates, prediction)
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


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine()
    app.state.word_engine = GestureSign()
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
def capabilities():
    engine = app.state.engine
    return {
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
        "skill_scoring": False,
        "error_diagnosis": False,
        "adaptive_feedback": False,
        "pilot": True,
        "recommended_for_integration_trial": engine.provider == "onnx_alphabet",
        "webcam_validation_complete": False,
        "pretrained_adoption_recommended": False,
        "legacy_score_semantics": "classifier confidence, never learner skill score",
    }


@app.post("/api/v1/ai/predict/landmarks", response_model=Prediction)
def landmark_prediction(payload: LandmarkRequest):
    return app.state.engine.landmarks(payload)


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
    prediction = word_prediction(payload)
    target = label_key(payload.target_label).upper()
    feedback = Error.error_detection(
        word_frame_points(payload.frames), target, fps=payload.fps,
        image_width=payload.image_width, image_height=payload.image_height,
        prediction=prediction,
    )
    return jsonable_encoder(
        feedback,
        custom_encoder={np.ndarray: lambda a: a.tolist(), np.generic: lambda v: v.item()},
    )


@app.get("/api/v1/ai/words/capabilities")
def word_capabilities():
    engine = app.state.word_engine
    return {
        "model_version": engine.meta["version"],
        "feature_version": str(engine.meta["featureVersion"]),
        "supported_targets": [row["label"] for row in engine.labels if row["shipped"]],
        "coordinate_space": "mediapipe_holistic_image_normalized_v1",
        "mirrored": False,
        "max_duration_ms": 5000,
        "confidence_threshold": engine.meta["calibration"]["notSureBelow"],
    }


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
