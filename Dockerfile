# syntax=docker/dockerfile:1
# Supply your verified vLLM image to ENGINE_IMAGE before building the engine.
ARG ENGINE_IMAGE=python:3.12-slim
FROM python:3.12-slim AS wheels
WORKDIR /src
COPY . .
RUN python -m pip wheel --no-deps --wheel-dir=/wheels . ./inference

FROM ${ENGINE_IMAGE} AS engine
RUN python -c "import importlib.util as u, sys; u.find_spec('vllm') or sys.exit('Supply ENGINE_IMAGE with a compatible vLLM runtime')"
COPY --from=wheels /wheels /wheels
RUN python -m pip install --no-cache-dir "skydivelight[engine]==0.8.0" /wheels/skydivelight_inference-*.whl /wheels/skydivelight-*.whl
ENTRYPOINT ["skydivelight-inference"]
CMD ["/config/engine.toml"]
