# Python 3.10 compiler environment for bmodel-tools.
#
# This image intentionally does not download models, mount devices, or probe
# hardware during the build.  Conversion is an explicit runtime step.
FROM sophgo/tpuc_dev:latest

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace/bmodel-tools

COPY requirements.txt requirements-tpu.txt pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --upgrade pip \
 && python -m pip install -r requirements-tpu.txt \
 && python -m pip install --no-deps -e .

ENTRYPOINT ["python", "-m", "bmodel_tools"]
CMD ["--help"]
