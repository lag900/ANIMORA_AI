#!/usr/bin/env bash
# ANIMORA AI setup for Ubuntu. UNVALIDATED on a real GPU machine until you run it: report any failure.
# Downloads NO model weights unless you pass --download KEY... and type 'yes'. Re-run safely: finished steps are skipped (resume).
#   ./setup.sh                      venv + torch + deps + ComfyUI + storage plan (no models)
#   ./setup.sh --download sd15      also download SD 1.5 fp16 (+ asks to confirm size)
#   ./setup.sh --download sd15 ip-adapter sdxl
#   ./setup.sh --no-comfyui         skip ComfyUI
#   ./setup.sh --reset              forget progress and redo every step
# Env: ANIMORA_HOME (default ~/animora-data), ANIMORA_MODELS_DIR (default $ANIMORA_HOME/models, e.g. an external SSD), TORCH_INDEX (override wheel index)
set -euo pipefail
cd "$(dirname "$0")"
ANIMORA_HOME="${ANIMORA_HOME:-$HOME/animora-data}"
export ANIMORA_MODELS_DIR="${ANIMORA_MODELS_DIR:-$ANIMORA_HOME/models}"
STATE="$ANIMORA_HOME/.setup_state"; VENV="$PWD/.venv"; LOG="$ANIMORA_HOME/setup.log"
mkdir -p "$ANIMORA_HOME" "$ANIMORA_MODELS_DIR" reports
touch "$STATE"
COMFY=1; DOWNLOADS=(); MODE=""
for a in "$@"; do case "$a" in
  --download) MODE=dl;; --no-comfyui) COMFY=0;; --reset) : > "$STATE";;
  -h|--help) sed -n '2,12p' "$0"; exit 0;;
  *) if [ "$MODE" = dl ]; then DOWNLOADS+=("$a"); else echo "unknown arg $a"; exit 2; fi;;
esac; done
say(){ printf '\n== %s\n' "$*" | tee -a "$LOG"; }
done_(){ grep -qx "$1" "$STATE"; }
mark(){ echo "$1" >> "$STATE"; }
fail(){ echo "FAILED: $*  (see $LOG; fix and re-run ./setup.sh, finished steps are skipped)" | tee -a "$LOG"; exit 1; }

say "1/9 Python"
PY=$(command -v python3 || true); [ -n "$PY" ] || fail "python3 not found: sudo apt install python3 python3-venv python3-pip git"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' || fail "need Python >= 3.10, found $("$PY" -V)"
"$PY" -c 'import venv, ensurepip' 2>/dev/null || fail "python3-venv missing: sudo apt install python3-venv"
echo "python: $("$PY" -V) at $PY"; command -v git >/dev/null || fail "git missing: sudo apt install git"
command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg missing (needed for animatic/assembly): sudo apt install ffmpeg"

say "2/9 virtualenv"
if ! done_ venv || [ ! -x "$VENV/bin/python" ]; then "$PY" -m venv "$VENV" || fail "venv creation"; mark venv; fi
PIP="$VENV/bin/pip"; PYV="$VENV/bin/python"; "$PIP" install -q --upgrade pip wheel >>"$LOG" 2>&1

say "3/9 NVIDIA driver / CUDA check"
if ! command -v nvidia-smi >/dev/null; then fail "nvidia-smi not found: install the NVIDIA driver (sudo ubuntu-drivers autoinstall) and reboot"; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOG"
CUDA_VER=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -1)
[ -n "$CUDA_VER" ] || fail "could not read the CUDA version from nvidia-smi"
echo "driver supports CUDA runtime up to $CUDA_VER"

say "4/9 PyTorch (CUDA build matching the driver)"
if [ -z "${TORCH_INDEX:-}" ]; then
  MAJ=${CUDA_VER%%.*}; MIN=${CUDA_VER##*.}; N=$((MAJ*100+MIN))
  if   [ $N -ge 1208 ]; then TORCH_INDEX=cu128
  elif [ $N -ge 1206 ]; then TORCH_INDEX=cu126
  elif [ $N -ge 1204 ]; then TORCH_INDEX=cu124
  elif [ $N -ge 1201 ]; then TORCH_INDEX=cu121
  else fail "driver CUDA $CUDA_VER is too old for current PyTorch wheels: update the NVIDIA driver"; fi
fi
if ! done_ "torch-$TORCH_INDEX"; then
  "$PIP" install torch torchvision --index-url "https://download.pytorch.org/whl/$TORCH_INDEX" >>"$LOG" 2>&1 || fail "torch install from $TORCH_INDEX (override with TORCH_INDEX=cu124 ./setup.sh)"
  mark "torch-$TORCH_INDEX"
fi
"$PYV" - <<'PYEOF' || fail "PyTorch cannot use the GPU (driver/torch mismatch). Run: .venv/bin/python scripts/test_cuda.py"
import torch, sys
print("torch", torch.__version__, "cuda build", torch.version.cuda, "available", torch.cuda.is_available())
sys.exit(0 if torch.cuda.is_available() else 1)
PYEOF

say "5/9 Python dependencies"
if ! done_ deps; then "$PIP" install -e '.[gpu,dev]' >>"$LOG" 2>&1 || fail "pip install -e .[gpu,dev]"; mark deps; fi

say "6/9 ComfyUI (optional local backend; M2 generation uses diffusers directly, ComfyUI is installed and pointed at the same model folder)"
if [ $COMFY = 1 ]; then
  if ! done_ comfyui; then
    [ -d "$ANIMORA_HOME/ComfyUI/.git" ] || git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$ANIMORA_HOME/ComfyUI" >>"$LOG" 2>&1 || fail "ComfyUI clone"
    grep -vi '^torch' "$ANIMORA_HOME/ComfyUI/requirements.txt" > "$ANIMORA_HOME/comfy-req.txt"
    "$PIP" install -r "$ANIMORA_HOME/comfy-req.txt" >>"$LOG" 2>&1 || fail "ComfyUI requirements"
    cat > "$ANIMORA_HOME/ComfyUI/extra_model_paths.yaml" <<YAML
animora:
    base_path: $ANIMORA_MODELS_DIR
YAML
    mark comfyui
  fi
  echo "ComfyUI at $ANIMORA_HOME/ComfyUI (start: $VENV/bin/python $ANIMORA_HOME/ComfyUI/main.py --listen 127.0.0.1 --lowvram)"
else echo "skipped"; fi

say "7/9 Existing model detection + storage calculation (15 GB free-disk floor)"
"$VENV/bin/animora" models plan sd15 sdxl ip-adapter 2>&1 | tee -a "$LOG" || echo "WARNING: could not fetch live file sizes (offline?)"

say "8/9 Model downloads"
if [ ${#DOWNLOADS[@]} -gt 0 ]; then
  "$VENV/bin/animora" models download "${DOWNLOADS[@]}" || fail "model download (partial files are kept and resume on re-run)"
else echo "none requested. To download: ./setup.sh --download sd15 ip-adapter   (SDXL is ~6.6 GB, SD1.5 ~2.1 GB, IP-Adapter ~2.6 GB)"; fi

say "9/9 Hardware report"
"$VENV/bin/python" scripts/check_hardware.py | tail -n 40
echo; echo "Setup finished. Next: ./run_diagnostics.sh   then   $VENV/bin/animora demo --auto-approve"
