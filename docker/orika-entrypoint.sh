#!/bin/sh
set -eu

model_source=/opt/orika/model/best.pt
model_target="${ORIKA_MODEL_PATH:-/data/best.pt}"

mkdir -p "$(dirname "$model_target")"

if [ ! -s "$model_target" ]; then
    cp "$model_source" "$model_target"
fi

exec "$@"
