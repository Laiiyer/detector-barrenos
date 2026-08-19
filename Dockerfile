FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    ORIKA_DATA_DIR=/data \
    HOME=/tmp/orika

WORKDIR /app

RUN addgroup --system orika && adduser --system --ingroup orika orika

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install torch==2.13.0+cpu torchvision==0.28.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt && \
    pip uninstall -y opencv-python && \
    pip install --force-reinstall --no-deps opencv-python-headless==5.0.0.93

ENV YOLO_CONFIG_DIR=/data/config

COPY app.py index.html ./
COPY static ./static
COPY best.pt /opt/orika/model/best.pt
COPY docker/orika-entrypoint.sh ./docker/orika-entrypoint.sh

RUN mkdir -p /data/config/Ultralytics /tmp/orika && \
    chmod +x /app/docker/orika-entrypoint.sh && \
    chown -R orika:orika /app /data /tmp/orika /opt/orika

USER orika

EXPOSE 5000

ENTRYPOINT ["/app/docker/orika-entrypoint.sh"]

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "300", "--access-logfile", "-", "--error-logfile", "-", "app:app"]
