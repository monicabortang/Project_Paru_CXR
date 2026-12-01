FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/tmp/torch

WORKDIR /app

COPY requirements-mobile.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-mobile.txt

COPY src ./src
COPY mobile_app ./mobile_app
COPY model ./model

RUN chgrp -R 0 /app && chmod -R g=u /app

USER 1001
EXPOSE 8080
CMD ["python", "-m", "mobile_app.server", "--run", "model", "--port", "8080"]
