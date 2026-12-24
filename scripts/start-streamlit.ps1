$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root 'backend'
$Python = Join-Path (Join-Path (Join-Path $Backend '.venv-hf') 'Scripts') 'python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw "Python environment not found at $Python. Install backend/requirements-streamlit.txt first." }
Start-Process powershell.exe -ArgumentList @('-NoExit','-Command',"Set-Location -LiteralPath '$Backend'; & '$Python' -m streamlit run streamlit_app.py")
Write-Host 'Started the optional Streamlit interface at http://localhost:8501.'
Write-Host 'Stop the main StudySphere services first so both interfaces do not write the FAISS index concurrently.'
