$ErrorActionPreference = 'Stop'

$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root 'backend'
$Frontend = Join-Path $Root 'frontend'
$Python = Join-Path (Join-Path (Join-Path $Backend '.venv-hf') 'Scripts') 'python.exe'

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python environment not found at $Python. Create backend/.venv-hf and install backend/requirements-streamlit.txt first."
}
if (-not (Test-Path -LiteralPath (Join-Path $Frontend 'node_modules'))) {
    throw 'Frontend dependencies are missing. Run npm install in the frontend folder first.'
}

Start-Process powershell.exe -ArgumentList @(
    '-NoExit', '-Command', "Set-Location -LiteralPath '$Backend'; `$env:STUDYSPHERE_RAG_BACKEND='chroma'; & '$Python' -m uvicorn app.main:app --reload --port 8001"
)
Start-Process powershell.exe -ArgumentList @(
    '-NoExit', '-Command', "Set-Location -LiteralPath '$Frontend'; npm run dev"
)

Write-Host 'StudySphere started:'
Write-Host '  Main app: http://localhost:5173'
Write-Host '  API: http://localhost:8001'
Write-Host '  RAG engine: ChromaDB + Ollama (llama3.2)'
Write-Host '  Optional Streamlit demo: run .\scripts\start-streamlit.ps1 separately'
