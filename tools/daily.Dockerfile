ARG BASE=scratch
FROM ${BASE}
ARG VERSION
WORKDIR /opt/skydivelight
ENV PYTHONPATH=/opt/skydivelight PYTHONDONTWRITEBYTECODE=1
COPY inference/ inference/
COPY shared/ shared/
COPY deployment/ deployment/
COPY skydivelight/ skydivelight/
COPY transport/ transport/
RUN chmod -R a+rX /opt/skydivelight && \
    python3 -c "import os; from inference.vllm_backend.compatibility import check_runtime; check_runtime(os.environ['VERSION'])" \
    && python3 -m skydivelight serve --help >/dev/null
ENTRYPOINT ["python3", "-m", "skydivelight"]
