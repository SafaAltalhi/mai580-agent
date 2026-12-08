<#
MAI580 Final Integration: isolated clean-clone test in Windows PowerShell.
Requires an explicit -CopyEnv switch to copy the local secret file only into
an isolated sibling folder for the test; never logs its content or commits it.
The copied .env is deleted from the clone in the finally block.

Run only AFTER committing/pushing the final integration files:
  .\tools\verify_clean_clone.ps1 -CopyEnv

This command performs a git clone and pip install; it DOES NOT call an LLM.
#>
[CmdletBinding()]
param(
    [string]$Destination = "",
    [switch]$CopyEnv
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$parent = Split-Path $root -Parent
if (-not $Destination) { $Destination = Join-Path $parent 'mai580-final-clean-clone' }
if (-not [System.IO.Path]::IsPathRooted($Destination)) {
    $Destination = Join-Path $root $Destination
}
$private = Join-Path $parent 'mai580-final-demo-local'
New-Item -ItemType Directory -Force -Path $private | Out-Null
$proof = Join-Path $private 'clean_clone_result.txt'

if (-not $CopyEnv) {
    throw "Add -CopyEnv to authorize temporary copying of your existing .env only for offline tests. No API call is made."
}
if (-not (Test-Path (Join-Path $root '.env'))) { throw 'Local .env not found' }
if (Test-Path $Destination) { throw "Destination exists; choose another -Destination: $Destination" }
if (-not (Test-Path (Join-Path $root 'requirements.txt'))) { throw 'Source requirements.txt missing' }
$remote = (& git -C $root remote get-url origin).Trim()
if ($LASTEXITCODE -ne 0 -or -not $remote) { throw 'Git origin unavailable' }
Write-Host "Cloning current remote main into isolated folder: $Destination"
& git clone --single-branch --branch main $remote $Destination
if ($LASTEXITCODE -ne 0) { throw 'Git clone failed' }
$envTarget = Join-Path $Destination '.env'
$passed = $false
try {
    # Check that the cloned repository ignores credentials BEFORE copying.
    & git -C $Destination check-ignore -q .env
    if ($LASTEXITCODE -ne 0) { throw 'Clone does not ignore .env; refusing to copy secrets' }
    Copy-Item -Path (Join-Path $root '.env') -Destination $envTarget
    Push-Location $Destination
    try {
        if (Get-Command 'py' -ErrorAction SilentlyContinue) {
            & py -3.13 -m venv .venv
        } else {
            & python -m venv .venv
        }
        if ($LASTEXITCODE -ne 0) { throw 'Creating clean virtual environment failed' }
        $python = Join-Path $Destination '.venv\Scripts\python.exe'
        & $python -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Installing requirements failed' }
        & $python -m pip check
        if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed' }
        & $python -m pytest tests -q
        if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed on clean clone' }
        & $python run_final.py --check
        if ($LASTEXITCODE -ne 0) { throw 'Final integration preflight failed' }
        $passed = $true
    } finally {
        Pop-Location
    }
} finally {
    if (Test-Path $envTarget) { Remove-Item -LiteralPath $envTarget -Force }
    $date = (Get-Date).ToString('yyyy-MM-ddTHH:mm:ssK')
    if ($passed) {
        "PASS | $date | clean clone + pip install + pip check + full pytest + final preflight" |
          Set-Content -Path $proof -Encoding UTF8
        Write-Host "PASS: clean clone verification completed. Sanitized evidence: $proof"
    } else {
        "INCOMPLETE/FAIL | $date | review terminal output; no API was called" |
          Set-Content -Path $proof -Encoding UTF8
        Write-Host "Clean-clone check failed; see terminal output. Sanitized status: $proof"
    }
}
