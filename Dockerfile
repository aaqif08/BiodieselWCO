FROM node:22-bookworm-slim AS frontend
WORKDIR /frontend
COPY web/frontend/package*.json ./
RUN npm ci
COPY web/frontend/ ./
RUN npm run build

FROM python:3.14-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 BROWSER_PATH=/usr/bin/chromium
RUN apt-get update && apt-get install -y --no-install-recommends chromium curl libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
COPY web/backend/requirements.txt web/backend/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && pip install --no-cache-dir -r requirements-limix.txt -r web/backend/requirements.txt
COPY *.py WCO_FINAL_dataset.xlsx ./
COPY web/backend/ web/backend/
COPY results/ results/
COPY checkpoints/ checkpoints/
RUN curl -fL --retry 3 https://huggingface.co/stable-ai/LimiX-2M/resolve/641d8b8/LimiX-2M.ckpt -o checkpoints/LimiX-2M.ckpt && echo "16f385d5201dc17cd6a8eb18becb0b4f8b3603838423b9f06062106acc965513  checkpoints/LimiX-2M.ckpt" | sha256sum -c -
COPY --from=frontend /frontend/dist web/frontend/dist
RUN useradd --create-home dashboard && chown dashboard results
USER dashboard
CMD ["sh", "-c", "exec python -m uvicorn web.backend.main:app --host 0.0.0.0 --port \"$PORT\""]
ENV PORT=8000
