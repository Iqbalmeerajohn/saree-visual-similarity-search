# Hugging Face Spaces no longer offers a `streamlit` SDK -- create_repo rejects it
# with: Invalid option: expected one of "gradio"|"docker"|"static". So the Streamlit
# app ships as a Docker Space instead. `app_port` in README.md's front matter must
# match the port Streamlit binds below.

FROM python:3.13-slim

# Spaces runs the container as uid 1000. Creating that user up front and installing
# as them keeps pip's --user path and the HF cache writable at runtime.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# Dependencies first, so the (slow) torch install is cached across code changes.
COPY --chown=user requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Application, index artifacts and thumbnails. .dockerignore keeps the 130 MB of
# raw source imagery and any local .env out of the image.
COPY --chown=user . ./

ENV HF_HOME=/home/user/.cache/huggingface \
    TORCH_THREADS=4 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PYTHONUNBUFFERED=1

EXPOSE 7860

# Fail fast and visibly if the committed index is missing, rather than letting the
# app boot and then error on the first query.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
