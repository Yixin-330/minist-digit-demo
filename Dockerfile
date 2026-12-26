FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PORT=10000

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app.py data.py models.py demo_preprocess.py serve.py ./
COPY web/ ./web/
COPY vgg_outputs/vgg_10/best.pt ./vgg_outputs/vgg_10/best.pt

RUN useradd --create-home --uid 1000 appuser
USER appuser
EXPOSE 10000
CMD ["python", "serve.py"]
