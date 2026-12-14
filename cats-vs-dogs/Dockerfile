FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_PATH=/app/models/mobilenetv2-12.onnx

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY templates/ templates/
COPY static/ static/

RUN python - <<'PY'
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

model_url = (
    "https://github.com/onnx/models/raw/refs/heads/main/"
    "validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
)
model_path = Path(os.environ["MODEL_PATH"])
model_path.parent.mkdir(parents=True, exist_ok=True)
temporary_path = None

try:
    with urllib.request.urlopen(model_url, timeout=60) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > 32 * 1024 * 1024:
            raise RuntimeError("Pretrained model exceeds the expected size limit")
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=model_path.parent, suffix=".part", delete=False
        ) as downloaded:
            temporary_path = Path(downloaded.name)
            total_bytes = 0
            while chunk := response.read(64 * 1024):
                total_bytes += len(chunk)
                if total_bytes > 32 * 1024 * 1024:
                    raise RuntimeError("Pretrained model exceeds the expected size limit")
                downloaded.write(chunk)

    if total_bytes == 0:
        raise RuntimeError("Pretrained model download was empty")
    os.replace(temporary_path, model_path)
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("Unexpected MobileNetV2 model input/output count")
    if inputs[0].shape[0] not in (1, "batch_size") or inputs[0].shape[1:] != [
        3,
        224,
        224,
    ]:
        raise RuntimeError(f"Unexpected MobileNetV2 input shape: {inputs[0].shape}")
    if outputs[0].shape[1:] != [1000]:
        raise RuntimeError(f"Unexpected MobileNetV2 output shape: {outputs[0].shape}")
    sample = np.zeros((1, 3, 224, 224), dtype=np.float32)
    scores = session.run(None, {inputs[0].name: sample})[0]
    if scores.shape != (1, 1000) or not np.isfinite(scores).all():
        raise RuntimeError(f"Unexpected MobileNetV2 output shape: {scores.shape}")
    model_path.chmod(0o444)
finally:
    if temporary_path is not None and temporary_path.exists():
        temporary_path.unlink()
PY

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app app \
    && chown -R app:app /app

USER app

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3).read()"

CMD ["gunicorn", "--bind=0.0.0.0:5000", "--workers=2", "--threads=2", "--timeout=60", "app:app"]
