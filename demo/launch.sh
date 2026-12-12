#!/usr/bin/env bash
set -euo pipefail
demo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=${CASUAL_EXO2EGO_PACKAGE:-$(dirname -- "$demo")}

# Any Python 3.12 environment works (Conda, venv, uv, ...). Override with CASUAL_EXO2EGO_PYTHON.
python=${CASUAL_EXO2EGO_PYTHON:-python}
command -v -- "$python" >/dev/null || { echo "launch.sh: '$python' not found; activate your Python 3.12 environment or set CASUAL_EXO2EGO_PYTHON" >&2; exit 1; }
"$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' \
    || { echo "launch.sh: '$python' is not Python 3.12 (the PyTorch3D wheel in requirements.txt is cp312)" >&2; exit 1; }
export CASUAL_EXO2EGO_PACKAGE="$(realpath -- "$package")"
export CASUAL_EXO2EGO_DEMO_WORK="${CASUAL_EXO2EGO_DEMO_WORK:-${TMPDIR:-/tmp}/casual-exo2ego-demo-$UID}"
umask 077
mkdir -p -- "$CASUAL_EXO2EGO_DEMO_WORK"
export CASUAL_EXO2EGO_DEMO_WORK="$(realpath -- "$CASUAL_EXO2EGO_DEMO_WORK")"
export PYTHONPATH="$CASUAL_EXO2EGO_PACKAGE/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export GRADIO_ANALYTICS_ENABLED=False
exec "$python" -B "$demo/app.py" "$@"
