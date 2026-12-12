#!/bin/sh
# Install Weaver.
#
#   curl -fsSL https://raw.githubusercontent.com/trowel344/weaver/master/install.sh | sh
#
# Picks the CUDA build when an NVIDIA GPU (sm_75 or newer) is present and the CPU
# build otherwise, checks the download against its SHA-256, and puts `weaver`,
# `pack_q4` and `loopedtrans_pack` (the packers `weaver pull` / `weaver import`
# run) in ~/.local/bin. Nothing runs as root and nothing outside that
# directory is touched.
#
# Settings (environment variables):
#   WEAVER_VERSION   a release tag such as v0.7.0 (default: the latest release)
#   WEAVER_VARIANT   cuda or cpu (default: detected)
#   WEAVER_BIN_DIR   where to install (default: ~/.local/bin)
#   WEAVER_REPO      owner/name on GitHub (default: trowel344/weaver)

set -eu

REPO=${WEAVER_REPO:-trowel344/weaver}
VERSION=${WEAVER_VERSION:-latest}
BIN_DIR=${WEAVER_BIN_DIR:-$HOME/.local/bin}
VARIANT=${WEAVER_VARIANT:-auto}

say() { printf '%s\n' "$*"; }
die() { printf 'weaver install: %s\n' "$*" >&2; exit 1; }

# Prebuilt binaries are Linux x86_64 only; everything else builds from source.
os=$(uname -s)
arch=$(uname -m)
if [ "$os" != Linux ] || [ "$arch" != x86_64 ]; then
    die "no prebuilt binary for $os $arch. Build from source instead:
  git clone https://github.com/$REPO && cd weaver && cargo install --path crates/weaver-engine --bin weaver --bin pack_q4"
fi

# The binaries are built for x86-64-v3 (AVX2 and FMA, Intel Haswell / AMD Zen and later).
if ! grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
    die "this CPU has no AVX2, which the prebuilt binaries need. Build from source instead:
  git clone https://github.com/$REPO && cd weaver && cargo install --path crates/weaver-engine --bin weaver --bin pack_q4"
fi

if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL --retry 3 -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -q -O "$2" "$1"; }
else
    die "needs curl or wget"
fi
command -v sha256sum >/dev/null 2>&1 || die "needs sha256sum (coreutils)"
command -v tar >/dev/null 2>&1 || die "needs tar"

# GPU: the kernels need compute capability 7.5 or newer (RTX 20-series, GTX 16-series,
# T4 and later).
gpu=""
if [ "$VARIANT" = auto ]; then
    VARIANT=cpu
    if command -v nvidia-smi >/dev/null 2>&1; then
        line=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)
        if [ -n "$line" ]; then
            gpu=${line%,*}
            cap=$(printf '%s' "${line##*,}" | tr -d ' ')
            major=${cap%%.*}
            minor=${cap#*.}
            case "$major$minor" in
                ''|*[!0-9]*) VARIANT=cuda ;;  # an old nvidia-smi without compute_cap: let the engine decide
                *) if [ "$major" -gt 7 ] || { [ "$major" -eq 7 ] && [ "$minor" -ge 5 ]; }; then VARIANT=cuda; fi ;;
            esac
            if [ "$VARIANT" = cpu ]; then
                say "Found $gpu (compute $cap); Weaver's GPU path needs 7.5 or newer, so installing the CPU build."
            fi
        elif nvidia-smi >/dev/null 2>&1; then
            VARIANT=cuda
        fi
    fi
fi
case "$VARIANT" in cuda|cpu) ;; *) die "WEAVER_VARIANT must be cuda or cpu, not $VARIANT" ;; esac

asset=weaver-x86_64-linux-$VARIANT
if [ "$VERSION" = latest ]; then
    base=https://github.com/$REPO/releases/latest/download
else
    base=https://github.com/$REPO/releases/download/$VERSION
fi
# For testing a build before it is published: a directory holding the tarballs.
[ -n "${WEAVER_INSTALL_FROM:-}" ] && base=file://$WEAVER_INSTALL_FROM

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

say "Downloading Weaver ($VARIANT build${gpu:+ for $gpu})..."
if [ -n "${WEAVER_INSTALL_FROM:-}" ]; then
    cp "$WEAVER_INSTALL_FROM/$asset.tar.gz" "$WEAVER_INSTALL_FROM/$asset.tar.gz.sha256" "$tmp/" \
        || die "no $asset.tar.gz in $WEAVER_INSTALL_FROM"
else
    fetch "$base/$asset.tar.gz" "$tmp/$asset.tar.gz" || die "download failed: $base/$asset.tar.gz"
    fetch "$base/$asset.tar.gz.sha256" "$tmp/$asset.tar.gz.sha256" || die "checksum download failed"
fi
(cd "$tmp" && sha256sum -c "$asset.tar.gz.sha256" >/dev/null 2>&1) || die "checksum mismatch; the download is corrupt, try again"

tar -xzf "$tmp/$asset.tar.gz" -C "$tmp"
mkdir -p "$BIN_DIR"
for b in weaver pack_q4 loopedtrans_pack; do
    [ -f "$tmp/$asset/$b" ] || die "the archive has no $b"
    # Write beside the target and rename, so a running weaver is never overwritten in place.
    cp "$tmp/$asset/$b" "$BIN_DIR/.$b.new"
    chmod 755 "$BIN_DIR/.$b.new"
    mv -f "$BIN_DIR/.$b.new" "$BIN_DIR/$b"
done

say "Installed weaver, pack_q4 and loopedtrans_pack to $BIN_DIR"
# `weaver update` runs this to replace an install that already works.
[ -n "${WEAVER_UPDATING:-}" ] && exit 0
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *)
        say ""
        say "$BIN_DIR is not on your PATH. Add it with:"
        say "  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> ~/.bashrc && . ~/.bashrc"
        ;;
esac

say ""
say "Next, download a model and start chatting:"
if [ "$VARIANT" = cuda ]; then
    say "  weaver pull Qwen/Qwen3.5-4B      # 8.8 GB, fits an 8 GB card"
else
    say "  weaver pull Qwen/Qwen2.5-0.5B-Instruct   # 1 GB, fine on a CPU"
fi
say "  weaver"
