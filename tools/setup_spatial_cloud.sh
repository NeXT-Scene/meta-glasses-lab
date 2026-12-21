#!/usr/bin/env bash
# Prepare the Linux CPU workflow. Services are started separately after restore.
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init --recursive --jobs 3
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info >= (3, 11), "Use Python 3.11+ for .venv"'
make install
.venv/bin/python -m pip install -r apps/spatial_ai/requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m apps.spatial_ai.assets
.venv/bin/python -m apps.spatial_ai.smoke

java -version
cd repos/visor-kit
dest=tools/cli/build/install
if [[ ! -x "$dest/visor/bin/visor" ]]; then
    # The pinned gitlink only differs from the upstream tag in CI workflows.
    if [[ "$(git rev-parse HEAD)" != 489d5fc11f480fcfb2c8de5bff8916f33ba6462d ]]; then
        echo 'Review the CLI release and checksum for the new visor-kit revision.' >&2
        exit 1
    fi
    if [[ -e "$dest/visor" ]]; then
        echo "Preserving existing $dest/visor. Check its bin/visor executable." >&2
        exit 1
    fi
    mkdir -p "$dest"
    tmp=$(mktemp -d "$dest/.setup.XXXXXXXX")
    curl -fsSL --retry 3 https://github.com/macedonga/visor-kit/releases/download/v0.1.2/visor-0.1.2.zip -o "$tmp/visor.zip"
    echo "902deb6926a91dd09721ae8d046c838b11857efcf3317782ced637d8152db40f  $tmp/visor.zip" | sha256sum -c -
    unzip -q "$tmp/visor.zip" -d "$tmp"
    test -x "$tmp/visor-0.1.2/bin/visor"
    mv -Tn "$tmp/visor-0.1.2" "$dest/visor"
    unlink "$tmp/visor.zip"
    rmdir "$tmp"
fi
"$dest/visor/bin/visor" --version
