# Shared environment for all Slurm jobs.
# A machine sets TETCN_DATA, TETCN_RUNS and optionally PY before sourcing; the defaults are FarmShare's.
export TETCN_HOME=${TETCN_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)}
# Sherlock: machine-local paths (sherlock/site.env, not in git) take precedence over the FarmShare defaults below.
[ -f "$TETCN_HOME/sherlock/site.env" ] && source "$TETCN_HOME/sherlock/site.env"
export TETCN_DATA=${TETCN_DATA:-/scratch/users/azq/tetcn_data}
export TETCN_RUNS=${TETCN_RUNS:-/scratch/users/azq/tetcn_runs}
export PYTHONUNBUFFERED=1
PY=${PY:-$TETCN_HOME/.venv/bin/python}
CODE=$TETCN_HOME/tetcn.py
