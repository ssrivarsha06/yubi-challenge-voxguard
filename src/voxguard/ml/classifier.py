"""Calibrated per-turn text classifiers: ``ml.abuse`` on agent turns, ``ml.distress`` on customer turns.

Model (one per label in ``LABEL_SPEAKER``)
------------------------------------------
features     char_wb TF-IDF n-grams (2-5) + word TF-IDF n-grams (1-2), stacked side by side. Character
             n-grams survive ASR misspellings, inflection and Hinglish/Tanglish code-mixing; word n-grams
             carry phrase cues ("tell your employer").
classifier   liblinear logistic regression with balanced class weights, wrapped in
             ``CalibratedClassifierCV`` (isotonic by default) so the monitors' review band ``[lo, hi)``
             thresholds real probabilities rather than raw margins.

Training-cost trade-off (deliberate, docs/CONTRACTS.md section 5): the vectorizers are unsupervised, so
they are fit ONCE on the label's texts and the feature matrix is computed once; only the classifier is
cross-validated. The vocabulary / IDF statistics therefore include each calibration fold's own texts (a
label-free, transductive leak) in exchange for a ~5x cheaper fit.

Determinism: examples are put into a canonical order before fitting, so a model is a function of the
*multiset* of examples, the seed and the hyper-parameters - never of the order the examples arrived in.
That is exactly what the logical ``fingerprint()`` claims, and it is tested bitwise.

Artefacts: ``save()`` writes ``model.joblib`` (a pickle of plain dicts + scikit-learn objects, no VoxGuard
classes) and ``manifest.json`` (sha256, fingerprint, library versions, per-label counts). ``load()``
verifies the checksum on the exact bytes it then unpickles, and refuses other library versions. The
checksum detects corruption and partial writes; it is not a signature - unpickling executes code, so only
load artefacts from a trusted store.
"""

from __future__ import annotations

import io
import json
import logging
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, get_args

import joblib
import numpy as np
import scipy
import sklearn
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from voxguard.canonical import canonical_json, fingerprint, sha256_hex
from voxguard.errors import ModelArtifactError
from voxguard.ml.base import LABEL_SPEAKER
from voxguard.normalize import normalize
from voxguard.schemas import TurnExample

logger = logging.getLogger(__name__)

Calibration = Literal["isotonic", "sigmoid", "none"]
CALIBRATIONS: Final[tuple[str, ...]] = get_args(Calibration)

MODEL_FILE: Final = "model.joblib"
MANIFEST_FILE: Final = "manifest.json"
ARTIFACT_KIND: Final = "voxguard.turn_classifier"
FORMAT_VERSION: Final = 1

# Hyper-parameters (docs/CONTRACTS.md section 5). All of them feed the logical fingerprint.
_CHAR_NGRAMS: Final = (2, 5)
_CHAR_MAX_FEATURES: Final = 60_000
_WORD_NGRAMS: Final = (1, 2)
_WORD_MAX_FEATURES: Final = 20_000
_WORD_TOKEN_PATTERN: Final = r"(?u)\b\w+\b"  # keeps 1-char tokens ("i", "2") the sklearn default drops
_MIN_DF: Final = 2
_LOGREG_C: Final = 4.0
_LOGREG_MAX_ITER: Final = 2000
_MAX_SEED: Final = 2**32 - 1  # numpy RandomState limit used by liblinear / StratifiedKFold
# zlib level 3 shrinks the artefact ~3x for a few hundred ms; the output stays byte-deterministic.
_JOBLIB_COMPRESS: Final = ("zlib", 3)
# Libraries whose objects are pickled inside model.joblib; any version drift makes the artefact unsafe.
_PINNED_LIBRARIES: Final = ("numpy", "scikit-learn", "scipy")


def _hyperparameters(cv: int) -> dict[str, Any]:
    return {
        "char": {"analyzer": "char_wb", "ngram_range": list(_CHAR_NGRAMS), "max_features": _CHAR_MAX_FEATURES},
        "word": {
            "analyzer": "word",
            "ngram_range": list(_WORD_NGRAMS),
            "max_features": _WORD_MAX_FEATURES,
            "token_pattern": _WORD_TOKEN_PATTERN,
        },
        "tfidf": {"sublinear_tf": True, "min_df": _MIN_DF, "dtype": "float32"},
        "logreg": {
            "C": _LOGREG_C,
            "class_weight": "balanced",
            "solver": "liblinear",
            "max_iter": _LOGREG_MAX_ITER,
        },
        "cv": cv,
    }


def _make_features() -> FeatureUnion:
    common: dict[str, Any] = {"sublinear_tf": True, "min_df": _MIN_DF, "dtype": np.float32}
    return FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=_CHAR_NGRAMS, max_features=_CHAR_MAX_FEATURES, **common
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=_WORD_NGRAMS,
                    token_pattern=_WORD_TOKEN_PATTERN,
                    max_features=_WORD_MAX_FEATURES,
                    **common,
                ),
            ),
        ]
    )


def _make_logreg(seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=_LOGREG_C,
        class_weight="balanced",
        solver="liblinear",
        max_iter=_LOGREG_MAX_ITER,
        random_state=seed,
    )


def _library_versions() -> dict[str, str]:
    return {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


@dataclass(frozen=True, slots=True)
class _LabelModel:
    """Fitted artefacts of one label (scikit-learn ships no type hints, hence ``Any``)."""

    features: Any  # FeatureUnion(char_wb TF-IDF, word TF-IDF), fit once on the label's texts
    calibrated: Any  # CalibratedClassifierCV, or ``uncalibrated`` itself when calibration == "none"
    uncalibrated: Any  # LogisticRegression fit on all of the label's examples
    n_examples: int
    n_positive: int


@dataclass(frozen=True, slots=True)
class _TrainingInfo:
    seed: int
    calibration: str
    cv: int
    training_sha256: str  # sha256 of the sorted canonical JSON lines of every example given to train()
    sklearn_version: str  # version that FIT the model (part of the logical fingerprint)


class _FileEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


class _LabelCounts(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_examples: int = Field(ge=0)
    n_positive: int = Field(ge=0)


class _TrainingParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    calibration: str
    cv: int


class _Manifest(BaseModel):
    """Schema of ``manifest.json``; the same model writes and validates it. No timestamps, on purpose."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact: Literal["voxguard.turn_classifier"]
    format_version: Literal[1]
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    files: dict[str, _FileEntry]
    versions: dict[str, str]
    training: _TrainingParams
    labels: dict[str, _LabelCounts]


class TurnClassifier:
    """Calibrated per-label turn classifier; implements ``voxguard.ml.base.TurnScorer``.

    Build instances with :meth:`train` or :meth:`load`. They are immutable, and prediction is thread-safe
    (scikit-learn estimators are only read).
    """

    __slots__ = ("_fingerprint", "_info", "_models")

    def __init__(self, models: Mapping[str, _LabelModel], info: _TrainingInfo) -> None:
        self._models: dict[str, _LabelModel] = dict(sorted(models.items()))
        self._info = info
        self._fingerprint = fingerprint(
            {
                "calibration": info.calibration,
                "hyperparameters": _hyperparameters(info.cv),
                "labels": list(self._models),
                "seed": info.seed,
                "sklearn": info.sklearn_version,
                "training_examples_sha256": info.training_sha256,
            }
        )

    # ---- training ---------------------------------------------------------------------------
    @classmethod
    def train(
        cls,
        examples: Sequence[TurnExample],
        *,
        seed: int = 0,
        calibration: Calibration = "isotonic",
        cv: int = 5,
    ) -> TurnClassifier:
        """Fit one calibrated model per label of ``LABEL_SPEAKER``.

        A label trains on the examples whose ``speaker`` is ``LABEL_SPEAKER[label]`` and whose ``labels``
        contain it (values must be 0/1); texts are ``normalize(example.text).text``. Raises ``ValueError``
        for invalid parameters, a label with < 2 classes, or too few examples per class for ``cv`` folds.
        """
        if calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}, got {calibration!r}")
        if isinstance(cv, bool) or not isinstance(cv, int) or cv < 2:
            raise ValueError(f"cv must be an int >= 2, got {cv!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= _MAX_SEED:
            raise ValueError(f"seed must be an int in [0, 2**32 - 1], got {seed!r}")

        # Canonical order makes the fitted model independent of the input order (see module docstring).
        lines = sorted(
            ((canonical_json(ex.model_dump(mode="json")), ex) for ex in examples), key=lambda pair: pair[0]
        )
        ordered = [ex for _, ex in lines]
        normalized: dict[str, str] = {}  # memo: templated corpora repeat the same utterances many times
        models = {
            label: _fit_label(label, *_label_data(label, ordered, normalized), seed, calibration, cv)
            for label in sorted(LABEL_SPEAKER)
        }
        info = _TrainingInfo(
            seed=seed,
            calibration=calibration,
            cv=cv,
            training_sha256=sha256_hex("\n".join(line for line, _ in lines)),
            sklearn_version=sklearn.__version__,
        )
        return cls(models, info)

    # ---- TurnScorer ---------------------------------------------------------------------------
    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._models)

    def predict_proba(self, label: str, normalized_texts: Sequence[str]) -> list[float]:
        """Calibrated P(label = 1) per text, clipped to [0, 1]. Inputs are ``normalize(text).text``."""
        model = self._label_model(label)
        return _positive_proba(model.features, model.calibrated, normalized_texts)

    def predict_proba_uncalibrated(self, label: str, normalized_texts: Sequence[str]) -> list[float]:
        """P(label = 1) of the logistic regression fit on all data, before calibration (for metrics)."""
        model = self._label_model(label)
        return _positive_proba(model.features, model.uncalibrated, normalized_texts)

    def fingerprint(self) -> str:
        """Logical model identity: sha256 over labels, hyper-parameters, seed, calibration, the
        order-independent training-set digest and the scikit-learn version. Stable across runs."""
        return self._fingerprint

    @property
    def label_counts(self) -> dict[str, dict[str, int]]:
        """``{label: {"n_examples": n, "n_positive": k}}`` of the training data actually used."""
        return {
            label: {"n_examples": m.n_examples, "n_positive": m.n_positive} for label, m in self._models.items()
        }

    def _label_model(self, label: str) -> _LabelModel:
        try:
            return self._models[label]
        except KeyError:
            raise KeyError(f"no model for label {label!r}; known labels: {self.labels}") from None

    # ---- persistence --------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Write ``model.joblib`` then ``manifest.json`` (the commit record) into ``directory``.

        Both files are replaced atomically, so a reader never sees a half-written file; a crash between
        the two writes leaves a checksum mismatch that ``load`` rejects. Returns ``directory``.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        joblib.dump(self._payload(), buffer, compress=_JOBLIB_COMPRESS)
        blob = buffer.getvalue()
        _atomic_write(root / MODEL_FILE, blob)
        info = self._info
        manifest = _Manifest(
            artifact=ARTIFACT_KIND,
            format_version=FORMAT_VERSION,
            fingerprint=self._fingerprint,
            files={MODEL_FILE: _FileEntry(sha256=sha256_hex(blob), size_bytes=len(blob))},
            versions=_library_versions(),
            training=_TrainingParams(seed=info.seed, calibration=info.calibration, cv=info.cv),
            labels={label: _LabelCounts(**counts) for label, counts in self.label_counts.items()},
        )
        text = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False)
        _atomic_write(root / MANIFEST_FILE, (text + "\n").encode("utf-8"))
        logger.info("saved turn classifier %s to %s (%d bytes)", self._fingerprint[:12], root, len(blob))
        return root

    @classmethod
    def load(cls, directory: str | Path) -> TurnClassifier:
        """Load an artefact written by :meth:`save`.

        Raises ``ModelArtifactError`` if a file is missing or malformed, the model's sha256 differs from
        the manifest, the artefact was written with other numpy / scipy / scikit-learn versions, or the
        restored model's fingerprint differs from the manifest's.
        """
        root = Path(directory)
        manifest = _read_manifest(root / MANIFEST_FILE)
        drift = {
            lib: (manifest.versions.get(lib), current)
            for lib, current in _library_versions().items()
            if manifest.versions.get(lib) != current
        }
        if drift:
            detail = ", ".join(f"{lib} {saved} (installed {current})" for lib, (saved, current) in drift.items())
            raise ModelArtifactError(f"{root}: artefact built with other library versions: {detail}")
        entry = manifest.files.get(MODEL_FILE)
        if entry is None:
            raise ModelArtifactError(f"{root / MANIFEST_FILE}: no entry for {MODEL_FILE}")
        blob = _read_bytes(root / MODEL_FILE)
        actual = sha256_hex(blob)
        if actual != entry.sha256:
            raise ModelArtifactError(
                f"{root / MODEL_FILE}: sha256 {actual} does not match the manifest ({entry.sha256})"
            )
        try:
            # Unpickle the bytes that were just verified (not a re-read of the file: no TOCTOU window).
            payload = joblib.load(io.BytesIO(blob))
        except Exception as exc:  # unpickling can fail in many library-specific ways
            raise ModelArtifactError(f"{root / MODEL_FILE}: cannot unpickle: {type(exc).__name__}: {exc}") from exc
        model = cls._from_payload(payload)
        if model.fingerprint() != manifest.fingerprint:
            raise ModelArtifactError(
                f"{root}: restored model fingerprint {model.fingerprint()} != manifest {manifest.fingerprint}"
            )
        return model

    def _payload(self) -> dict[str, Any]:
        info = self._info
        return {
            "artifact": ARTIFACT_KIND,
            "format_version": FORMAT_VERSION,
            "info": {
                "seed": info.seed,
                "calibration": info.calibration,
                "cv": info.cv,
                "training_sha256": info.training_sha256,
                "sklearn_version": info.sklearn_version,
            },
            "models": {
                label: {
                    "features": m.features,
                    "calibrated": m.calibrated,
                    "uncalibrated": m.uncalibrated,
                    "n_examples": m.n_examples,
                    "n_positive": m.n_positive,
                }
                for label, m in self._models.items()
            },
        }

    @classmethod
    def _from_payload(cls, payload: object) -> TurnClassifier:
        if (
            not isinstance(payload, dict)
            or payload.get("artifact") != ARTIFACT_KIND
            or payload.get("format_version") != FORMAT_VERSION
        ):
            raise ModelArtifactError(f"{MODEL_FILE} does not hold a {ARTIFACT_KIND} v{FORMAT_VERSION} payload")
        try:
            info = _TrainingInfo(**payload["info"])
            models = {label: _LabelModel(**entry) for label, entry in payload["models"].items()}
        except (KeyError, TypeError, AttributeError) as exc:
            raise ModelArtifactError(f"malformed {MODEL_FILE} payload: {exc}") from exc
        if set(models) != set(LABEL_SPEAKER):
            raise ModelArtifactError(f"artefact labels {sorted(models)} != expected {sorted(LABEL_SPEAKER)}")
        for label, m in models.items():
            if not (
                isinstance(m.features, FeatureUnion)
                and isinstance(m.uncalibrated, LogisticRegression)
                and isinstance(m.calibrated, CalibratedClassifierCV | LogisticRegression)
            ):
                raise ModelArtifactError(f"label {label!r}: unexpected estimator types in {MODEL_FILE}")
            for estimator in (m.calibrated, m.uncalibrated):
                if getattr(estimator, "classes_", np.empty(0)).tolist() != [0, 1]:
                    raise ModelArtifactError(f"label {label!r}: estimator classes are not [0, 1]")
        return cls(models, info)


# ---- helpers ------------------------------------------------------------------------------------
def _label_data(
    label: str, examples: Sequence[TurnExample], normalized: dict[str, str]
) -> tuple[list[str], np.ndarray]:
    """Normalised texts and 0/1 targets of the examples that train ``label``."""
    speaker = LABEL_SPEAKER[label]
    texts: list[str] = []
    targets: list[int] = []
    for ex in examples:
        if ex.speaker != speaker or label not in ex.labels:
            continue
        value = ex.labels[label]
        if value not in (0, 1):
            raise ValueError(f"label {label!r} of {ex.call_id}#{ex.turn_id} must be 0 or 1, got {value!r}")
        text = normalized.get(ex.text)
        if text is None:
            text = normalized[ex.text] = normalize(ex.text).text
        texts.append(text)
        targets.append(int(value))
    return texts, np.asarray(targets, dtype=np.int64)


def _fit_label(
    label: str, texts: list[str], y: np.ndarray, seed: int, calibration: str, cv: int
) -> _LabelModel:
    n_positive = int(y.sum())
    n_negative = len(y) - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError(
            f"label {label!r} has < 2 classes ({n_positive} positive / {n_negative} negative examples)"
        )
    if calibration != "none" and min(n_positive, n_negative) < cv:
        raise ValueError(
            f"label {label!r}: {calibration} calibration with cv={cv} needs >= {cv} examples of each class "
            f"({n_positive} positive / {n_negative} negative)"
        )
    features = _make_features()
    try:
        matrix = features.fit_transform(texts)
    except ValueError as exc:  # e.g. every n-gram occurs in fewer than min_df texts
        raise ValueError(f"label {label!r}: cannot build features: {exc}") from exc
    uncalibrated = _make_logreg(seed).fit(matrix, y)
    if calibration == "none":
        calibrated = uncalibrated
    else:
        folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        calibrated = CalibratedClassifierCV(_make_logreg(seed), method=calibration, cv=folds).fit(matrix, y)
    logger.info(
        "trained %s: %d examples (%d positive), %d features, calibration=%s",
        label,
        len(y),
        n_positive,
        matrix.shape[1],
        calibration,
    )
    return _LabelModel(features, calibrated, uncalibrated, n_examples=len(y), n_positive=n_positive)


def _positive_proba(features: Any, estimator: Any, texts: Sequence[str]) -> list[float]:
    if isinstance(texts, str):
        raise TypeError("normalized_texts must be a sequence of strings, not a single string")
    if len(texts) == 0:
        return []
    matrix = features.transform(list(texts))
    # classes_ == [0, 1] (both present by construction, re-checked on load): column 1 is P(label = 1).
    proba = estimator.predict_proba(matrix)[:, 1]
    return [float(p) for p in np.clip(proba, 0.0, 1.0)]


def _atomic_write(path: Path, data: bytes) -> None:
    """Write through a temp file in the same directory + ``os.replace``: readers see old or new, never half."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ModelArtifactError(f"cannot read {path}: {exc}") from exc


def _read_manifest(path: Path) -> _Manifest:
    raw = _read_bytes(path)
    try:
        return _Manifest.model_validate_json(raw)
    except ValidationError as exc:
        raise ModelArtifactError(f"{path}: invalid manifest: {exc}") from exc
