from __future__ import annotations

import io
import os
import tempfile
import threading
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

BASE_DIR = Path(__file__).resolve().parent
APP_VERSION = "2.0.0"
MODEL_URL = (
    "https://github.com/onnx/models/raw/refs/heads/main/"
    "validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
)
MODEL_PATH = Path(
    os.environ.get("MODEL_PATH", str(BASE_DIR / "models" / "mobilenetv2-12.onnx"))
).expanduser()

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_MODEL_BYTES = 32 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
DOG_CLASS_INDICES = tuple(range(151, 269))
CAT_CLASS_INDICES = (281, 282, 283, 284, 285)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 64 * 1024


class ImageValidationError(ValueError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


def load_image(upload) -> Image.Image:
    filename = upload.filename or ""
    if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ImageValidationError("Choose a JPG, PNG, or WebP image.")

    image_bytes = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise ImageValidationError("The image must be 10 MB or smaller.")
    if not image_bytes:
        raise ImageValidationError("The selected file is empty.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as candidate:
                if candidate.format not in ALLOWED_FORMATS:
                    raise ImageValidationError("The file is not a supported image.")
                if candidate.width * candidate.height > MAX_IMAGE_PIXELS:
                    raise ImageValidationError(
                        "The image dimensions are too large to process."
                    )
                candidate.verify()

            with Image.open(io.BytesIO(image_bytes)) as candidate:
                return ImageOps.exif_transpose(candidate).convert("RGB")
    except ImageValidationError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as exc:
        raise ImageValidationError(
            "The image could not be read. Try a valid JPG, PNG, or WebP file."
        ) from exc


def preprocess_image(image: Image.Image) -> np.ndarray:
    width, height = image.size
    scale = 256 / min(width, height)
    resized = image.resize(
        (round(width * scale), round(height * scale)),
        Image.Resampling.BILINEAR,
    )
    left = (resized.width - 224) // 2
    top = (resized.height - 224) // 2
    cropped = resized.crop((left, top, left + 224, top + 224))

    pixels = np.asarray(cropped, dtype=np.float32) / 255.0
    normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return normalized.transpose((2, 0, 1))[None, ...]


def download_model(model_path: Path) -> None:
    temporary_path: Path | None = None
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
            length = response.headers.get("Content-Length")
            if length and int(length) > MAX_MODEL_BYTES:
                raise ModelUnavailableError("The pretrained model file is too large.")

            with tempfile.NamedTemporaryFile(
                mode="wb", dir=model_path.parent, suffix=".part", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                total_bytes = 0
                while chunk := response.read(64 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_MODEL_BYTES:
                        raise ModelUnavailableError(
                            "The pretrained model file is too large."
                        )
                    temporary_file.write(chunk)

        if total_bytes == 0:
            raise ModelUnavailableError("The pretrained model download was empty.")
        os.replace(temporary_path, model_path)
    except ModelUnavailableError:
        raise
    except (OSError, TimeoutError, urllib.error.URLError, ValueError) as exc:
        raise ModelUnavailableError(
            "Could not download the pretrained model. Check network access or set "
            "MODEL_PATH to a local MobileNetV2 ONNX model file."
        ) from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class CatsDogsClassifier:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._session: ort.InferenceSession | None = None
        self._lock = threading.Lock()

    def _get_session(self) -> ort.InferenceSession:
        with self._lock:
            if self._session is not None:
                return self._session

            if not self.model_path.is_file():
                download_model(self.model_path)

            try:
                session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise ModelUnavailableError(
                    "The ONNX model could not be loaded. Check MODEL_PATH and the "
                    "model file."
                ) from exc

            if len(session.get_inputs()) != 1:
                raise ModelUnavailableError(
                    "The ONNX model does not have the expected single image input."
                )
            self._session = session
            return session

    def predict(self, image: Image.Image) -> tuple[str, float]:
        session = self._get_session()
        try:
            output = session.run(
                None,
                {session.get_inputs()[0].name: preprocess_image(image)},
            )[0]
        except (RuntimeError, ValueError) as exc:
            raise ModelUnavailableError("The image could not be classified.") from exc

        scores = np.asarray(output, dtype=np.float64)
        if scores.shape != (1, 1000) or not np.isfinite(scores).all():
            raise ModelUnavailableError(
                "The ONNX model returned unexpected classification scores."
            )

        logits = scores[0] - np.max(scores[0])
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()

        dog_score = float(np.max(probabilities[list(DOG_CLASS_INDICES)]))
        cat_score = float(np.max(probabilities[list(CAT_CLASS_INDICES)]))
        if dog_score > cat_score:
            return "Dog", dog_score
        return "Cat", cat_score


classifier = CatsDogsClassifier(MODEL_PATH)


@app.context_processor
def inject_app_version():
    return {"app_version": APP_VERSION}


@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION}, 200


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return render_template(
            "index.html", error="Choose an image to classify."
        ), 400

    try:
        image = load_image(upload)
    except ImageValidationError as exc:
        return render_template("index.html", error=str(exc)), 400

    try:
        label, confidence = classifier.predict(image)
    except ModelUnavailableError as exc:
        app.logger.error("Classification unavailable: %s", exc)
        return render_template("index.html", error=str(exc)), 503

    return render_template(
        "index.html",
        prediction=label,
        confidence=f"{confidence:.1%}",
        filename=Path(upload.filename).name,
    )


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    return render_template(
        "index.html", error="The image must be 10 MB or smaller."
    ), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
