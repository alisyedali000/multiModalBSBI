FROM python:3.10-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-space.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY assets ./assets
COPY src ./src
COPY knowledge_base ./knowledge_base
COPY indices ./indices
COPY models ./models
COPY .streamlit ./.streamlit

# Pre-download CLIP + Whisper so first visitor does not wait on Hub downloads
RUN python -c "\
from transformers import CLIPModel, CLIPProcessor; \
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32'); \
CLIPModel.from_pretrained('openai/clip-vit-base-patch32')" \
 && python -c "import whisper; whisper.load_model('base')"

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true", "--server.enableXsrfProtection", "false", "--server.maxUploadSize", "200"]
