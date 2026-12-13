# The image of an agent run (tools/factortest/README.md "Agent runs"): Ubuntu 24.04, Python with Lite-STEP's
# requirements, node and pi, Xvfb and Mesa (d3d12 for the GPU under WSL, llvmpipe without), and Ginnung Datum
# as an exported Linux build. No secrets: the OpenRouter key is only ever in the gate container's environment.
#
# Built by build.sh, never by CI: the build context holds the exported Datum (MIT binaries) and Datum's Python
# tools, which come from the private Datum source and are compiled here; only their bytecode reaches the final
# stage, so no Datum source file is in the image an agent runs in.

FROM ubuntu:24.04 AS base
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv python3-pip git ca-certificates curl xz-utils \
      xvfb xauth mesa-utils libgl1 libgl1-mesa-dri libglx-mesa0 libegl1 libgles2 \
      libxcursor1 libxinerama1 libxrandr2 libxi6 libxkbcommon0 libxkbcommon-x11-0 libfontconfig1 libdbus-1-3 \
      libasound2t64 libpulse0 libudev1 libwayland-client0 libwayland-cursor0 libwayland-egl1 \
    && rm -rf /var/lib/apt/lists/*
# Node 24 LTS (pi needs >= 22.19), from nodejs.org, checked against its SHASUMS256
RUN cd /tmp && curl --proto '=https' --tlsv1.2 -fsSL https://nodejs.org/dist/latest-v24.x/SHASUMS256.txt -o sums \
    && f="$(grep -o 'node-v24[.0-9]*-linux-x64.tar.xz$' sums | head -1)" \
    && curl --proto '=https' --tlsv1.2 -fsSLO "https://nodejs.org/dist/latest-v24.x/$f" && grep " $f$" sums | sha256sum -c - \
    && tar -xJf "$f" -C /usr/local --strip-components=1 && rm "$f" sums && node --version
# pi, the same harness and version as Gróa's image (groa-worker docker/Dockerfile)
RUN npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.3.0 && npm cache clean --force
# Python: one venv for the agent, Lite-STEP's requirements and the factor graph's
COPY requirements.txt factorgraph-requirements.txt /opt/req/
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -q -r /opt/req/requirements.txt \
      -r /opt/req/factorgraph-requirements.txt pytest ruff
ENV PATH=/opt/venv/bin:$PATH

# Datum's Python tools, compiled to bytecode with this image's Python; the sources stay in this stage
FROM base AS datum-tools
COPY datum/tools /src/tools
COPY shim.py /src/shim.py
RUN python3 /src/shim.py /src/tools /out/tools

FROM base
COPY --from=datum-tools /out/tools /opt/datum/tools
COPY datum/engine /opt/datum/engine
COPY datum/ginnung-datum.x86_64 datum/LICENSE.txt override.cfg /opt/datum/
COPY godot-wrapper.sh /opt/datum/bin/godot
COPY entry.sh datum_check.py gate.py netpolicy.json check_result.py factortest_contract.py /opt/harness/
RUN chmod 755 /opt/datum/ginnung-datum.x86_64 /opt/datum/bin/godot /opt/harness/entry.sh \
    && mkdir -p /opt/datum/engine/.godot/imported \
    && chmod -R a+rX /opt/datum /opt/harness \
    && userdel -r ubuntu 2>/dev/null; useradd -m -u 1000 -s /bin/bash agent
ENV DATUM_GL=d3d12 DISPLAY=:99
USER agent
WORKDIR /work
