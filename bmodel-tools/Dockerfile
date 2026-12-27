# Python 3.10 compiler environment for bmodel-tools.
#
# This image intentionally does not download models, fetch the reference bmodel,
# mount devices, or probe hardware during the build.  Conversion, `dfss`
# reference download, and device/numeric smoke checks are explicit runtime steps.
#
# Runtime volumes used by the documented command:
#   -v "$HOME/.cache/huggingface:/root/.cache/huggingface"
#   -v "/models/Qwen2.5-1.5B-Instruct:/models/Qwen2.5-1.5B-Instruct:ro"
#   -v "$PWD/reference:/workspace/bmodel-tools/reference:ro"
#   -v "$PWD/out:/workspace/bmodel-tools/out"
# Optional device access for the numeric smoke check:
#   --device /dev/bm-sophon0:/dev/bm-sophon0
FROM sophgo/tpuc_dev:latest

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace/bmodel-tools

COPY requirements.txt requirements-tpu.txt pyproject.toml README.md ./
COPY src ./src

RUN python -c "import sys; assert sys.version_info[:2] == (3, 10), sys.version" \
 && python -m pip install --upgrade pip \
 && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
 && python -m pip install -r requirements-tpu.txt \
 && python -m pip install --no-deps -e .

ENTRYPOINT ["python", "-m", "bmodel_tools"]
CMD ["--help"]
