# Python, git and SLURM on Debian, for a cluster of one node. run.sh says how to use it.
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends git slurm-wlm munge procps \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m tester
