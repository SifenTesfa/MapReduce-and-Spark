#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  printf '%s\n' 'Project Python is missing. Create .venv before launching.' >&2
  exit 1
fi
if ! "$python" -c 'import streamlit, pandas, plotly, pyspark' >/dev/null 2>&1; then
  printf '%s\n' 'Install the dashboard dependencies with .venv/bin/python -m pip install -r dashboard/requirements.txt' >&2
  exit 1
fi
if ! JAVA_HOME=$(/usr/libexec/java_home -v 17 2>/dev/null); then
  printf '%s\n' 'Java 17 is required for the saved Spark model.' >&2
  exit 1
fi
export JAVA_HOME
exec "$python" -m streamlit run "$root/dashboard/app.py" --server.address 127.0.0.1 "$@"
