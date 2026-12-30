# Image for the run_python tool (agent/sandbox.py). Each call runs in a new
# container from this image, without network, as an unprivileged user.
#
#   docker build -t agent-lab-sandbox sandbox/
FROM python:3.13-slim

RUN pip install --no-cache-dir numpy pandas matplotlib

# Charts render to files; matplotlib's cache goes to the writable /tmp.
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /tmp
USER 65534:65534
