#!/bin/sh
set -eu

REPO="${RUNE_REPO:-shba007/rune-infer}"
VERSION="${RUNE_VERSION:-latest}"
if [ -z "${RUNE_INSTALL_DIR:-}" ]; then
  case "${HOME:-}" in /*) ;; *) printf '%s\n' 'error: cannot resolve user home; set RUNE_INSTALL_DIR' >&2; exit 1 ;; esac
fi
INSTALL_DIR="${RUNE_INSTALL_DIR:-${HOME}/.rune}"

say()  { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

ROLE=${RUNE_INSTALL_ROLE:-${1:-}}
if [ -z "$ROLE" ]; then
  if ! { printf '%s' 'Install Rune Infer: [1] both, [2] master only, [3] worker (starts at sign-in): ' > /dev/tty && IFS= read -r ROLE < /dev/tty; } 2>/dev/null; then
    die 'set RUNE_INSTALL_ROLE=both, master, or worker for noninteractive installation'
  fi
fi
WORKER_ENROLL=0
case "$ROLE" in
  both|1) ROLES='master worker' ;;
  master|2) ROLES=master ;;
  worker|3) ROLES=worker; WORKER_ENROLL=1 ;;
  *) die 'choose both, master, or worker' ;;
esac

detect_platform() {
  if [ -n "${RUNE_PLATFORM:-}" ]; then printf '%s' "$RUNE_PLATFORM"; return; fi
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Linux)  os=linux ;;
    Darwin) os=macos ;;
    *) die "unsupported OS '$os'. On Windows use install.ps1; otherwise build from source: cargo install --git https://github.com/$REPO" ;;
  esac
  case "$arch" in
    x86_64|amd64)  arch=x64 ;;
    arm64|aarch64) arch=arm64 ;;
    *) die "unsupported CPU architecture '$arch'" ;;
  esac
  # A shell running under Rosetta reports x86_64 on Apple Silicon.
  if [ "$os-$arch" = macos-x64 ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = 1 ]; then
    arch=arm64
  fi
  printf '%s-%s' "$os" "$arch"
}

PLATFORM=$(detect_platform)
case "$PLATFORM" in
  linux-x64|linux-arm64|macos-arm64) ;;
  *) die "no prebuilt binary for '$PLATFORM'. Build from source: cargo install --git https://github.com/$REPO" ;;
esac

if [ -n "${RUNE_BASE_URL:-}" ]; then
  BASE="${RUNE_BASE_URL%/}"
elif [ "$VERSION" = "latest" ]; then
  BASE="https://github.com/$REPO/releases/latest/download"
else
  case "$VERSION" in v*) ;; *) VERSION="v$VERSION" ;; esac
  BASE="https://github.com/$REPO/releases/download/$VERSION"
fi

fetch() { # fetch <name> <dest>
  src="$BASE/$1"
  if [ -d "$BASE" ]; then
    [ -f "$src" ] || die "$src not found"
    cp "$src" "$2"
  elif have curl; then
    curl -fsSL --retry 3 -o "$2" "$src" || die "download failed: $src"
  elif have wget; then
    wget -q -O "$2" "$src" || die "download failed: $src"
  else
    die "need curl or wget to download files"
  fi
}

sha256_of() {
  if have sha256sum; then sha256sum "$1" | cut -d' ' -f1
  elif have shasum; then shasum -a 256 "$1" | cut -d' ' -f1
  elif have openssl; then openssl dgst -sha256 "$1" | sed 's/^.*= //'
  else return 1
  fi
}

have tar || die "need tar to unpack the download"

TMP=$(mktemp -d 2>/dev/null || mktemp -d -t rune-infer)
KEEP_TMP=0
WRITTEN=''
COMMITTED=0
cleanup() {
  if [ "$COMMITTED" = 0 ]; then
    for name in $WRITTEN; do
      if [ -f "$TMP/previous-$name" ]; then
        cp -p "$TMP/previous-$name" "$INSTALL_DIR/$name" || KEEP_TMP=1
      else
        rm -f "$INSTALL_DIR/$name" || KEEP_TMP=1
      fi
    done
  fi
  if [ "$KEEP_TMP" = 0 ]; then rm -rf "$TMP"; else warn "backup retained in $TMP"; fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM

as_root() {
  if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi
}

worker_dependencies() {
  [ "${RUNE_SKIP_DEPENDENCIES:-0}" != 1 ] || return 0
  missing_ffmpeg=0
  [ "$WORKER_ENROLL" = 1 ] || have ffmpeg || missing_ffmpeg=1
  case "$PLATFORM" in
    macos-*)
      [ "$missing_ffmpeg" = 1 ] || return 0
      have brew || die 'install Homebrew or provide FFmpeg on PATH'
      brew install ffmpeg
      ;;
    linux-*)
      if have apt-get; then
        set --
        [ "$missing_ffmpeg" = 0 ] || set -- "$@" ffmpeg
        if ! ldconfig -p 2>/dev/null | grep -q 'libgomp.so.1'; then set -- "$@" libgomp1; fi
        [ "$#" -eq 0 ] || { as_root apt-get update && as_root apt-get install -y "$@"; }
      elif have pacman; then
        [ "$missing_ffmpeg" = 0 ] || as_root pacman -S --needed --noconfirm ffmpeg
      elif have dnf; then
        [ "$missing_ffmpeg" = 0 ] || as_root dnf install -y ffmpeg-free
      elif [ "$missing_ffmpeg" = 1 ]; then
        die 'install FFmpeg using your system package manager and rerun the worker installer'
      fi
      ;;
  esac
  [ "$WORKER_ENROLL" = 1 ] || have ffmpeg || die 'FFmpeg is still unavailable after installing worker dependencies'
}

enroll_worker() (
  master=${RUNE_POOL_MASTER:-}
  model=${RUNE_POOL_MODEL:-}
  invite=${RUNE_POOL_INVITE:-}
  cfg_home="${RUNE_HOME:-$INSTALL_DIR/infer}"
  cfg_json="$cfg_home/config/config.json"
  if { [ -z "$master" ] || [ -z "$model" ]; } && [ ! -f "$cfg_json" ]; then
    say "Next: create $cfg_json with {\"master\": \"https://...\", \"model\": \"<model-id>\"} next to server.json, then run 'rune-infer-worker worker-setup --start-at-sign-in --offer-model-download' and 'rune-infer-worker worker-start'."
    return 0
  fi
  if [ -z "$invite" ] && [ -f "$cfg_json" ] && grep -q '"invite"[[:space:]]*:[[:space:]]*"[^"]' "$cfg_json"; then
    invite='__FROM_CONFIG__'
  fi
  if [ -z "$invite" ]; then
    invite=$(
      exec </dev/tty 2>/dev/tty
      saved_tty=$(stty -g) || exit 1
      trap 'stty "$saved_tty"' EXIT
      trap 'exit 1' HUP INT TERM
      stty -echo || exit 1
      printf '%s' 'One-time worker invitation: ' >&2
      IFS= read -r code || exit 1
      printf '\n' >&2
      printf '%s' "$code"
    ) || die 'set RUNE_POOL_INVITE or config.json invite for noninteractive setup'
  fi
  worker="$INSTALL_DIR/rune-infer-worker"
  if [ -z "${RUNE_HOME:-}" ]; then cd "$TMP"; fi
  set -- worker-setup
  if [ -n "$master" ]; then set -- "$@" --master "$master"; fi
  if [ -n "$model" ]; then set -- "$@" --model "$model"; fi
  set -- "$@" --start-at-sign-in
  if [ "$invite" = '__FROM_CONFIG__' ]; then
    if ( : </dev/tty ) 2>/dev/null; then
      "$worker" "$@" --offer-model-download < /dev/tty ||
        die 'worker enrollment failed; the worker executable is installed'
    else
      "$worker" "$@" ||
        die 'worker enrollment failed; the worker executable is installed'
    fi
  else
    if ( : </dev/tty ) 2>/dev/null; then
      RUNE_POOL_INVITE="$invite" "$worker" "$@" --offer-model-download < /dev/tty ||
        die 'worker enrollment failed; the worker executable is installed'
    else
      RUNE_POOL_INVITE="$invite" "$worker" "$@" ||
        die 'worker enrollment failed; the worker executable is installed'
    fi
  fi
  "$worker" worker-start || die 'worker enrollment succeeded but the worker did not start'
)

prepare_role() {
  bin="rune-infer-$1"
  archive="$bin-$PLATFORM.tar.gz"
  say "Preparing $bin ($PLATFORM, $VERSION)..."
  fetch "$archive" "$TMP/$archive"
  if [ "${RUNE_SKIP_VERIFY:-0}" = 1 ]; then
    warn 'skipping checksum verification'
  else
    fetch "$archive.sha256" "$TMP/$archive.sha256"
    expected=$(cut -d' ' -f1 "$TMP/$archive.sha256" | tr 'A-F' 'a-f')
    actual=$(sha256_of "$TMP/$archive") || die 'no SHA-256 tool found'
    [ "$expected" = "$actual" ] || die "checksum mismatch for $archive"
  fi
  tar -xzf "$TMP/$archive" -C "$TMP" -- "$bin" || die "could not unpack $archive"
  [ -f "$TMP/$bin" ] && [ ! -L "$TMP/$bin" ] || die "archive did not contain a regular $bin"
  chmod 755 "$TMP/$bin"
  candidate=$("$TMP/$bin" --version) || die "downloaded $bin did not start"
  case "$candidate" in "$bin "[0-9]*.[0-9]*.[0-9]*) ;; *) die "unexpected executable identity for $bin" ;; esac
  [ "$VERSION" = latest ] || [ "$candidate" = "$bin ${VERSION#v}" ] || die "$bin does not match requested version"
  printf '%s\n' "$candidate" > "$TMP/version-$bin"
  [ ! -L "$INSTALL_DIR/$bin" ] || die "destination is a link: $bin"
  if [ -e "$INSTALL_DIR/$bin" ]; then
    prior=$("$INSTALL_DIR/$bin" --version) || die "destination conflict: $bin"
    case "$prior" in "$bin "[0-9]*.[0-9]*.[0-9]*) ;; *) die "destination conflict: $bin" ;; esac
    cp -p "$INSTALL_DIR/$bin" "$TMP/previous-$bin"
  fi
}

prepare_shortcut() {
  name=rune-infer
  [ ! -L "$INSTALL_DIR/$name" ] || die 'the existing rune-infer shortcut is a link'
  if [ -e "$INSTALL_DIR/$name" ]; then
    if ! grep -Fqx '# Rune Infer master launcher' "$INSTALL_DIR/$name" 2>/dev/null; then
      die "destination conflicts with an existing rune-infer file"
    fi
    cp -p "$INSTALL_DIR/$name" "$TMP/previous-$name"
  fi
  cat > "$TMP/$name" <<'SH'
#!/bin/sh
# Rune Infer master launcher
exec "$(dirname "$0")/rune-infer-master" "$@"
SH
}

install_file() {
  name=$1
  staged=$(mktemp "$INSTALL_DIR/.rune-infer-install.XXXXXX") || die 'cannot stage executable'
  if ! { cp "$TMP/$name" "$staged" && chmod 755 "$staged" && mv -f "$staged" "$INSTALL_DIR/$name"; }; then
    rm -f "$staged"
    die "cannot install $name"
  fi
  WRITTEN="$name $WRITTEN"
}

mkdir -p "$INSTALL_DIR"
for role in $ROLES; do prepare_role "$role"; done
case " $ROLES " in *' master '*) prepare_shortcut ;; esac
case " $ROLES " in *' worker '*) worker_dependencies ;; esac
for role in $ROLES; do
  bin="rune-infer-$role"
  install_file "$bin"
  installed=$("$INSTALL_DIR/$bin" --version) || installed=''
  [ "$installed" = "$(cat "$TMP/version-$bin")" ] || die "installed $bin failed validation"
  if [ "$PLATFORM" != "${PLATFORM#macos}" ] && have xattr; then
    xattr -d com.apple.quarantine "$INSTALL_DIR/$bin" 2>/dev/null || true
  fi
  if [ "$role" = worker ] && [ -z "${RUNE_HOME:-}" ]; then
    (cd "$TMP" && "$INSTALL_DIR/$bin" setup) || die "could not initialize $bin configuration"
  else
    "$INSTALL_DIR/$bin" setup || die "could not initialize $bin configuration"
  fi
  say "Installed: $INSTALL_DIR/$bin ($installed)"
done
if [ -f "$TMP/rune-infer" ]; then
  install_file rune-infer
fi
COMMITTED=1

if [ "${RUNE_NO_MODIFY_PATH:-0}" != 1 ]; then
  case "${HOME:-}" in /*) ;; *) die "cannot resolve home for PATH update; set RUNE_NO_MODIFY_PATH=1" ;; esac
  case "${SHELL:-}" in */zsh) PROFILE="$HOME/.zprofile" ;; *) PROFILE="$HOME/.profile" ;; esac
  quoted=$(printf '%s' "$INSTALL_DIR" | sed "s/'/'\\\\''/g")
  if ! grep -Fq "$INSTALL_DIR" "$PROFILE" 2>/dev/null && ! grep -Fq "_rune_path='$quoted'" "$PROFILE" 2>/dev/null && ! { [ "$INSTALL_DIR" = "$HOME/.rune" ] && grep -Fq '$HOME/.rune' "$PROFILE" 2>/dev/null; }; then
    printf '\n# Rune shared PATH\n_rune_path='\''%s'\''\ncase ":$PATH:" in *":$_rune_path:"*) ;; *) export PATH="$_rune_path:$PATH" ;; esac\nunset _rune_path\n' "$quoted" >> "$PROFILE"
  fi
fi
say ""
case " $ROLES " in *' master '*) say "Start the dashboard with 'rune-infer serve'." ;; esac
if [ "$WORKER_ENROLL" = 1 ]; then
  enroll_worker
  say "Pause with 'rune-infer-worker worker-stop' and resume with 'rune-infer-worker worker-start'."
else
  case " $ROLES " in *' worker '*) say "Start the local worker with 'rune-infer-worker serve'." ;; esac
fi
