
# ── Base image — slim Python, no CUDA (HuggingFace free tier is CPU) ──
FROM python:3.10-slim
 
# ── System deps needed by astropy / lightkurve / matplotlib ───────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libffi-dev \
    libssl-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*
 
# ── Working directory ──────────────────────────────────────────────────
WORKDIR /app
 
# ── Copy requirements first (Docker cache layer) ───────────────────────
COPY requirements.txt .
 
# ── Install Python deps ────────────────────────────────────────────────
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt
 
# ── Copy all project files ─────────────────────────────────────────────
COPY . .
 
# ── HuggingFace Spaces expects port 7860 ──────────────────────────────
EXPOSE 7860
 
# ── Environment ────────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860
 
# ── Launch ─────────────────────────────────────────────────────────────
CMD ["python", "app.py"]
 