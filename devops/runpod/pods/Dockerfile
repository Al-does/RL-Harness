FROM python:3.13-bookworm@sha256:fde2524821fe198b3faf538f9857a50f511601eca65d8a2fa1517dc0565aa25f
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /usr/local/bin/uv

LABEL org.opencontainers.image.source="https://github.com/Al-does/RL-Harness" \
      org.opencontainers.image.description="JAX CUDA 13 RunPod Pod runner"

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends git openssh-server tini \
    && rm -f /etc/ssh/ssh_host_* \
    && rm -rf /var/lib/apt/lists/*

# Keep logging and metadata uploads separate from the experiment's locked venv.
RUN uv pip install --no-cache --system boto3==1.43.51 mlflow-skinny==3.14.0

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0"

COPY devops/runpod/execution/publication.py /opt/runpod/devops/runpod/execution/publication.py
COPY devops/runpod/pods/container_entrypoint.py /opt/runpod/container_entrypoint.py

EXPOSE 22

ENTRYPOINT ["/usr/bin/tini", "-s", "--", "/usr/local/bin/python", "/opt/runpod/container_entrypoint.py"]
