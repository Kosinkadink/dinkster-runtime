# Paths of the roomy MiniMax-H3 comparison with stock ComfyUI on RipperPC GPU 1.
# The layout under R is the one of dinkster-nodes tools/wan22_ti2v_5b/environment.sh:
# Dinkster (engine checkout), harness (Dinkster at the workflow benchmark revision),
# dinkster-nodes, dinkster-runtime, stock/venv, wheels/ and dk/ for the isolated
# installation, its home, its models and its outputs. Stock ComfyUI is the lane's
# clean reference checkout.
R=/mnt/data2/agent-lanes/shared-rank-planning-2374-20261224T1031Z/roomy
GPU_UUID=GPU-73bdaf24-bdbd-c2ee-7442-08a7f4ab3b9d
EVIDENCE=$R/evidence
INPUTS=$R/inputs
INSTALLATION=$R/dk/i
STOCK=/mnt/data2/agent-lanes/shared-rank-planning-2374-20261224T1031Z/comfy-reference
STOCK_COMMIT=3c786618c44d24ee483cc5a5ca9f943e10a8ee3a
DINKSTER_PORT=18952
STOCK_PORT=18953

# Supervisor commands on the isolated installation. Its home is inside the isolated root,
# so the engine grants no folder of the real account.
dkenv() {
  env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}" \
    HOME="$R/dk/home" DINKSTER_HOME="$R/dk/home/.dinkster" \
    UV_PROJECT_ENVIRONMENT="$R/Dinkster/.run/bootstrap" UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$HOME/.local/share/uv/python}" \
    uv run --project "$R/Dinkster" --locked --package dinkster-supervisor --no-dev --python 3.12 \
    python -m dinkster_supervisor.environment --root "$INSTALLATION" "$@"
}
