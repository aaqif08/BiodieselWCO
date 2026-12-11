param(
    [string]$EnvironmentName = ".venv",
    [switch]$InstallLimiX,
    [switch]$BuildWeb
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $venvPython = Join-Path $PSScriptRoot "$EnvironmentName\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $venvPython)) {
        py -3.14 -m venv $EnvironmentName
        if ($LASTEXITCODE -ne 0) { throw "Python 3.14 could not create the virtual environment." }
    }
    $requirement = if ($InstallLimiX) { "requirements-limix.txt" } else { "requirements-advanced.txt" }
    & $venvPython -m pip install -r $requirement -r web/backend/requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    & $venvPython -m pip check
    if ($LASTEXITCODE -ne 0) { throw "The isolated environment has conflicting packages." }
    & $venvPython -c "import sys, numpy, pandas, openpyxl, torch, tabm, fastapi, plotly; print(sys.executable); print(sys.version)"
    if ($LASTEXITCODE -ne 0) { throw "A shared dependency failed to import." }
    & $venvPython -c "from sklearn.compose import ColumnTransformer; from sklearn.ensemble import RandomForestRegressor"
    if ($LASTEXITCODE -ne 0) { Write-Warning "See ENVIRONMENT.md for the scikit-learn import diagnostic and the Colab workflow." }
    if ($InstallLimiX) {
        & $venvPython limix_runtime.py
        if ($LASTEXITCODE -ne 0) { throw "Could not install the LimiX-2M runtime." }
        & $venvPython -c "from limix_runtime import predictor_for_2m; predictor_for_2m()"
        if ($LASTEXITCODE -ne 0) { Write-Warning "See ENVIRONMENT.md for the LimiX import diagnostic." }
    }
    if ($BuildWeb) {
        npm.cmd --prefix web/frontend ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }
        npm.cmd --prefix web/frontend run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    }
} finally {
    Pop-Location
}
