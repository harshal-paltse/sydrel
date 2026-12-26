ARG PYTHON_BASE=docker.io/library/python:3.12-slim
FROM ${PYTHON_BASE}

LABEL org.opencontainers.image.title="Sydrel CLI" \
      org.opencontainers.image.description="Reliability gates for tabular machine learning pipelines" \
      org.opencontainers.image.source="https://github.com/harshal-paltse/sydrel" \
      org.opencontainers.image.url="https://sydrel.web.app/" \
      org.opencontainers.image.documentation="https://github.com/harshal-paltse/sydrel/blob/main/QUICK_START.md" \
      org.opencontainers.image.version="0.2.2" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/sydrel

RUN set -eux; \
    mkdir -p /tmp/sydrel-wheel; \
    python -m pip --isolated download \
        --index-url https://pypi.org/simple/ \
        --only-binary=:all: \
        --no-deps \
        --no-cache-dir \
        --dest /tmp/sydrel-wheel \
        "sydrel==0.2.2"; \
    echo "28dea8069586d6dafac1a9c60c257a196791741c69962d8429431c4882a388a6  /tmp/sydrel-wheel/sydrel-0.2.2-py3-none-any.whl" \
        | sha256sum --check -; \
    python -m pip --isolated install \
        --index-url https://pypi.org/simple/ \
        --only-binary=:all: \
        --no-cache-dir \
        "/tmp/sydrel-wheel/sydrel-0.2.2-py3-none-any.whl[cli]"; \
    python -m pip check; \
    test "$(sydrel version)" = "sydrel 0.2.2"; \
    rm -rf /tmp/sydrel-wheel; \
    groupadd --gid 10001 sydrel; \
    useradd --uid 10001 --gid 10001 \
        --create-home --home-dir /home/sydrel \
        --shell /usr/sbin/nologin sydrel; \
    mkdir -p /workspace; \
    chown 10001:10001 /workspace

WORKDIR /workspace

USER 10001:10001

ENTRYPOINT ["sydrel"]
CMD ["--help"]
