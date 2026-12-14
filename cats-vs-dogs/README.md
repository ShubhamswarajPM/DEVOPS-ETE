# Cats vs Dogs

A lightweight Flask image classifier using the pretrained MobileNetV2 ImageNet
model in ONNX format. It compares the model scores for the domestic-cat classes
and dog-breed classes; this is genuine model inference, not a random prediction
or a model trained specifically on a binary Cats vs Dogs dataset. Results are
best suited to images whose main subject is a cat or dog.

## Run locally

Use Python 3.9 or newer:

```sh
cd cats-vs-dogs
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open <http://localhost:5000>. The Flask development server listens on
`0.0.0.0:5000`. For a production-style Unix/Docker process, use:

```sh
gunicorn --bind 0.0.0.0:5000 app:app
```

`GET /health` returns the application status and version with HTTP 200.
The interface displays the current app version.

## Model

The app uses ONNX Model Zoo's pretrained
[MobileNetV2-1.0-fp32](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet)
(`mobilenetv2-12.onnx`, approximately 13.3 MB), trained on ImageNet. The model
is downloaded on the first classification request and cached under `models/`
when running outside Docker; the app therefore needs network access for its
first local prediction. The model file is not committed. To use a pre-downloaded
model outside Docker, set `MODEL_PATH` to its path before starting the app.

ONNX Runtime's CPU package runs inference on ARM64 Linux and macOS Apple
Silicon. The app resizes and center-crops images to 224 × 224, then applies the
ImageNet normalization expected by the ONNX Model Zoo model. It compares the
highest model probability among dog breeds (ImageNet class indices 151–268)
with the domestic-cat classes (281–285).

## Docker

Build an ARM64 image (the Dockerfile installs dependencies and downloads and
validates the pretrained model during the build):

```sh
docker buildx build --platform linux/arm64 --load -t cats-vs-dogs:v2 .
docker run --rm -p 5000:5000 cats-vs-dogs:v2
```

The model is included at `/app/models/mobilenetv2-12.onnx`, so classification
inside the built image does not need runtime network access. The image exposes
port 5000 and has a Docker health check against `/health`.

## Dependencies and input limits

Dependencies are listed in `requirements.txt`: Flask, Gunicorn, NumPy,
ONNX Runtime, and Pillow. Uploads are limited to 10 MB and supported formats
are JPG/JPEG, PNG, and WebP; oversized images are rejected.
