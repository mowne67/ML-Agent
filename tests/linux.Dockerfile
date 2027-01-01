# Stages: test (source checkout), package (the .deb), installed (that .deb on an Ubuntu without developer tools).
FROM node:24-bookworm-slim AS node
FROM ghcr.io/astral-sh/uv:latest AS uv

# What the libraries are installed from, without the app's own version: a release changes that,
# and would otherwise install every library again.
FROM node AS libraries
WORKDIR /libraries
COPY pyproject.toml uv.lock gui/package.json gui/package-lock.json ./
RUN sed -i '/^name = "mlagent"$/{n;s/^version = .*/version = "0"/}' pyproject.toml uv.lock \
 && sed -i '1,/node_modules\//s/"version": "[^"]*"/"version": "0.0.0"/' package.json package-lock.json

FROM ubuntu:24.04 AS display
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends xvfb xauth dbus-x11 xdotool imagemagick fonts-dejavu-core
COPY --from=node /usr/local/bin/node /usr/local/bin/node
RUN useradd -m -s /bin/bash dev && mkdir /src && chown dev /src

FROM display AS test
RUN apt-get install -y --no-install-recommends ca-certificates git procps xdg-utils libgtk-3-0 libnss3 libasound2t64 libgbm1 libgomp1 libglib2.0-bin
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm
COPY --from=uv /uv /usr/local/bin/uv
USER dev
WORKDIR /src
# Without compiled bytecode every container would compile the libraries again.
ENV UV_COMPILE_BYTECODE=1
COPY --chown=dev --from=libraries /libraries/pyproject.toml /libraries/uv.lock ./
RUN uv sync --frozen --no-install-project --managed-python --python 3.12
COPY --chown=dev --from=libraries /libraries/package.json /libraries/package-lock.json gui/
RUN cd gui && npm ci --ignore-scripts && node node_modules/esbuild/install.js && node node_modules/electron/install.js
COPY --chown=dev . .
RUN uv sync --frozen && npm --prefix gui run build:code

FROM test AS package
RUN npm --prefix gui run app -- /tmp/dist
FROM scratch AS files
COPY --from=package /tmp/dist /

FROM display AS installed
COPY --from=package /tmp/dist/*.deb /tmp/
# Refreshed here: a cached list names versions Ubuntu has since replaced.
RUN apt-get update && apt-get install -y --no-install-recommends /tmp/*.deb && rm /tmp/*.deb
COPY tests/linux-installed.cjs /
USER dev
WORKDIR /home/dev
