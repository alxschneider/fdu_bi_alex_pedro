# Build a notebook from notebooks_src, deploy it to Fabric, run it and pull its results.
#   .\tools\run_notebook.ps1 01_prepare_explore
# Requires: az login, and FABRIC_WORKSPACE_ID / FABRIC_LAKEHOUSE_ID / FABRIC_LAKEHOUSE_NAME set.
param([Parameter(Mandatory)][string]$Name, [switch]$NoRun)

$root = Split-Path $PSScriptRoot -Parent
$env:PYTHONUTF8 = "1"
python "$PSScriptRoot\py2nb.py" "$root\notebooks_src\$Name.py" "$root\notebooks\$Name.ipynb"
if (-not $?) { exit 1 }
python "$PSScriptRoot\fabric.py" deploy "$root\notebooks\$Name.ipynb"
if (-not $?) { exit 1 }
if ($NoRun) { exit 0 }
python "$PSScriptRoot\fabric.py" run $Name
if (-not $?) { exit 1 }
python "$PSScriptRoot\fabric.py" pull "d2/results/$Name" "$root\results\$Name"
