FROM python:3.13-slim
WORKDIR /app
# PyPI torch wheels bundle the CUDA runtime; the host only needs the NVIDIA driver
RUN pip install --no-cache-dir "torch==2.16.*" "tokenizers<1" numpy "rank-bm25==0.2.*"
COPY model.py train.py evaluate.py ./
ENTRYPOINT []
