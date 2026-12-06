#!/bin/zsh
set -eu
APP_DIR="${0:A:h}"

for interpreter in "${LEAFCHECK_PYTHON:-}" "$APP_DIR/.venv/bin/python" \
    "$HOME/Desktop/Brockport_Class/ML-Final-Project/.venv/bin/python" "$(command -v python3 || true)"; do
  if [[ -x "$interpreter" ]] && "$interpreter" -c 'import torch, PIL' >/dev/null 2>&1; then
    browser_args=()
    if [[ "${LEAFCHECK_OPEN_BROWSER:-1}" != 0 ]]; then browser_args=(--open-browser); fi
    exec "$interpreter" -B "$APP_DIR/server.py" "${browser_args[@]}" "$@"
  fi
done

print "LeafCheck needs Python with PyTorch and Pillow. Follow One-time setup in README.md."
if [[ -t 0 ]]; then read -r 'reply?Press Return to close. '; fi
exit 1
