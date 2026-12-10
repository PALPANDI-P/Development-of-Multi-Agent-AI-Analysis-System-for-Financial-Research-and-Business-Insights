Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Virtual environment not found. Create it with: python -m venv venv; .\venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}
& $python -m streamlit run app.py @args
