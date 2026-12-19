FROM python:3.13-slim@sha256:e123d49d13f666b842ae2b925bf30703910481c67c89edc0a6b42e09d2b2168d
WORKDIR /app
ENV NUMBA_CACHE_DIR=/tmp/numba OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --no-deps -r requirements.txt && python -m pip check
COPY *.py *.json Dockerfile ./
COPY archive/ ./archive/
ENTRYPOINT ["python","-B","run.py"]
CMD ["--data","/data","--out","/output"]
