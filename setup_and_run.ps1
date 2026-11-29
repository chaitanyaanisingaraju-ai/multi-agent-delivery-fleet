<#
.SYNOPSIS
    Finds a working Python for this project, repairs it if necessary, and runs a task.

.DESCRIPTION
    Windows machines routinely end up with several Python installations.  The `py`
    launcher picks the newest one, which is often NOT the one the project's
    packages were installed into -- that is what produces "No module named 'yaml'",
    and a Python installed without its standard tooling then also reports
    "No module named pip".

    This script does the whole thing for you:

      1. finds every Python on the machine (py launcher, PATH, common install
         folders) and skips the Microsoft Store placeholder that pretends to be
         Python but only opens the Store;
      2. picks the first one that already has this project's packages -- usually
         there is one, and then nothing needs installing at all;
      3. if none has them, repairs the best candidate: bootstraps pip with
         ensurepip, falling back to the official get-pip.py, then installs what
         is missing;
      4. sets PYTHONPATH and runs the task you asked for.

    The chosen interpreter is remembered in .python-path so later runs are instant.

.PARAMETER Task
    live      - the interactive operations console, runs until you close it (default)
    erl       - the simpler fixed-episode view driven by the trained ERL policy
    astar     - run the simulation driven by the original A* planner
    train     - train a new ERL policy
    evaluate  - compare ERL against A*, greedy and random
    plot      - regenerate the training and comparison figures
    test      - run the test suite
    check     - only report what was found; change nothing and run nothing

.PARAMETER Full
    Also install gymnasium and stable-baselines3 (which pulls in PyTorch, a
    multi-gigabyte download).  Only the older PPO milestone needs these; the
    simulation and all of the ERL code do not.

.EXAMPLE
    .\setup_and_run.ps1
    .\setup_and_run.ps1 -Task astar
    .\setup_and_run.ps1 -Task train -- --generations 50 --robots 20
#>
[CmdletBinding()]
param(
    [ValidateSet("fleet", "fleet-train", "fleet-eval", "live", "erl", "astar", "train", "evaluate", "plot", "test", "check")]
    [string]$Task = "fleet",

    [switch]$Full,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest = @()
)

# Deliberately "Continue": this script's whole job is to run commands that are
# expected to fail while it works out which Python is usable.  Under "Stop",
# stderr from a probing call would abort the script instead of being handled.
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"

$ScriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Definition }


function Find-ProjectRoot {
    <#  Locate the project regardless of where this script was saved.

        People routinely drop downloaded files into a "Downloads" or
        "Claude outputs" folder rather than into the project itself, and the
        symptom is a confusing "No module named 'warehouse_swarm'".  Rather than
        assume, look for the folder that actually contains the package: here
        first, then nearby folders, then a few levels up.
    #>
    param([string]$Start)

    $marker = "src\warehouse_swarm\__init__.py"
    $level = $Start
    for ($depth = 0; $depth -lt 4 -and $level; $depth++) {
        if (Test-Path -LiteralPath (Join-Path $level $marker)) {
            return (Resolve-Path -LiteralPath $level).Path
        }
        # Also check this level's immediate subfolders, which is what finds
        # ...\end_sem\RLE when the script was saved in ...\end_sem\something-else.
        $children = Get-ChildItem -LiteralPath $level -Directory -ErrorAction SilentlyContinue
        foreach ($child in $children) {
            if (Test-Path -LiteralPath (Join-Path $child.FullName $marker)) {
                return $child.FullName
            }
        }
        $level = Split-Path -Parent $level
    }
    return $null
}


$Root = Find-ProjectRoot -Start $ScriptDir
if (-not $Root) {
    Write-Host "Could not find the warehouse project from $ScriptDir" -ForegroundColor Red
    Write-Host "Looked for a folder containing src\warehouse_swarm\__init__.py" -ForegroundColor Yellow
    Write-Host "Move this script into the RLE folder (the one with scripts\ and src\) and run it again." -ForegroundColor Yellow
    exit 1
}
if ($Root -ne $ScriptDir) {
    Write-Host "Script is in : $ScriptDir" -ForegroundColor Gray
    Write-Host "Project found: $Root" -ForegroundColor Green
}
Set-Location -LiteralPath $Root

# Packages the simulation and the ERL pipeline actually need.  Deliberately not
# the whole requirements.txt: stable-baselines3 drags in PyTorch, which is a very
# large download and is only used by the older single-agent PPO milestone.
$CorePackages = @("numpy>=1.24", "pygame>=2.5", "PyYAML>=6.0", "matplotlib>=3.7", "pytest>=7.4", "networkx>=3.0")
$CoreImports = "import numpy, yaml, pygame, matplotlib, networkx"
$FullImports = "import numpy, yaml, pygame, matplotlib, networkx, torch, pettingzoo, gymnasium, stable_baselines3"

$RequiredImports = if ($Full) { $FullImports } else { $CoreImports }
$CachePath = Join-Path $Root ".python-path"


function Write-Step { param([string]$Message) Write-Host "`n$Message" -ForegroundColor Cyan }
function Write-Good { param([string]$Message) Write-Host "  $Message" -ForegroundColor Green }
function Write-Warn { param([string]$Message) Write-Host "  $Message" -ForegroundColor Yellow }
function Write-Info { param([string]$Message) Write-Host "  $Message" -ForegroundColor Gray }


function Invoke-Python {
    <#  Run an interpreter quietly and return $true when it exited cleanly.  #>
    param([string]$Exe, [string[]]$Arguments)
    try {
        $output = & $Exe @Arguments 2>&1
        return @{ Ok = ($LASTEXITCODE -eq 0); Output = ($output | Out-String).Trim() }
    }
    catch {
        return @{ Ok = $false; Output = $_.Exception.Message }
    }
}


function Get-InterpreterPath {
    <#  Ask a candidate command where its real executable lives.

        This turns "py -3.12", "python" and a bare path into one comparable
        thing, and it naturally filters out anything that cannot actually run.
    #>
    param([string]$Command, [string[]]$Prefix = @())
    $arguments = @($Prefix) + @("-c", "import sys; sys.stdout.write(sys.executable)")
    $result = Invoke-Python -Exe $Command -Arguments $arguments
    if ($result.Ok -and $result.Output) { return $result.Output.Trim() }
    return $null
}


function Test-IsStoreStub {
    <#  True for Windows' zero-byte "open the Store" alias, checked without
        executing it -- running one would pop the Store open in the user's face.
    #>
    param([string]$Path)
    try {
        $item = Get-Item -LiteralPath $Path -ErrorAction Stop
        return ($item.Length -eq 0)
    }
    catch {
        return $false
    }
}


function Find-Interpreters {
    <#  Every Python this machine can offer, best candidates first.  #>
    $found = New-Object System.Collections.Generic.List[string]

    # 1. The py launcher knows about every registered installation.  Ask for
    #    paths directly when it supports that, so nothing has to be executed
    #    just to be discovered.
    $paths = Invoke-Python -Exe "py" -Arguments @("--list-paths")
    if ($paths.Ok -and $paths.Output -match 'python\.exe') {
        foreach ($line in ($paths.Output -split "`r?`n")) {
            if ($line -match '(?<path>[A-Za-z]:\\[^\r\n]*?python\.exe)') {
                $found.Add($Matches['path'].Trim())
            }
        }
    }
    else {
        # Older launchers only list versions; resolve each one in turn.
        $listing = Invoke-Python -Exe "py" -Arguments @("--list")
        if ($listing.Ok) {
            # Modern launchers print "-V:3.12", older ones print "-3.12-64".
            # Note: not named $matches -- that is a PowerShell automatic variable.
            $versionMatches = [regex]::Matches($listing.Output, '-(?:V:)?(\d+\.\d+)')
            $versions = $versionMatches | ForEach-Object { $_.Groups[1].Value } |
                Select-Object -Unique |
                Sort-Object { [version]$_ } -Descending
            foreach ($version in $versions) {
                $path = Get-InterpreterPath -Command "py" -Prefix @("-$version")
                if ($path) { $found.Add($path) }
            }
        }
    }

    # 2. Whatever is on PATH.  Resolve the command to a file first: running the
    #    Microsoft Store placeholder would pop open the Store, so it is
    #    recognised by its path and never executed here.
    foreach ($name in @("python", "python3", "py")) {
        $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $command) { continue }
        if ($command.Source -like "*WindowsApps*") {
            $found.Add($command.Source)
            continue
        }
        $path = Get-InterpreterPath -Command $command.Source
        if ($path) { $found.Add($path) }
    }

    # 3. Common install locations, in case nothing is registered or on PATH.
    $patterns = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python3*\python.exe"),
        "C:\Python3*\python.exe",
        (Join-Path $env:ProgramFiles "Python3*\python.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Python3*\python.exe")
    )
    foreach ($pattern in $patterns) {
        if (-not $pattern) { continue }
        Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending |
            ForEach-Object { $found.Add($_.FullName) }
    }

    # 4. A previously chosen interpreter gets first refusal.
    if (Test-Path -LiteralPath $CachePath) {
        $cached = (Get-Content -LiteralPath $CachePath -Raw).Trim()
        if ($cached -and (Test-Path -LiteralPath $cached)) { $found.Insert(0, $cached) }
    }

    # De-duplicate and drop the Microsoft Store placeholder.  Windows ships an
    # "app execution alias" at WindowsApps\python.exe which is a zero-byte stub:
    # running it opens the Store rather than Python, so it must never be probed.
    # A genuine Store installation of Python also lives under WindowsApps but is
    # a real executable, which is why the test is the file size and not the path.
    $unique = [System.Collections.Generic.List[string]]::new()
    foreach ($path in $found) {
        if (-not $path) { continue }
        if ($unique -contains $path) { continue }
        if (Test-IsStoreStub -Path $path) {
            Write-Warn "ignoring the Microsoft Store placeholder at $path"
            continue
        }
        $unique.Add($path)
    }
    # Real installations first; a genuine Store install is a usable fallback.
    $real = @($unique | Where-Object { $_ -notlike "*WindowsApps*" })
    $store = @($unique | Where-Object { $_ -like "*WindowsApps*" })
    return $real + $store
}


function Get-PythonVersion {
    param([string]$Exe)
    $result = Invoke-Python -Exe $Exe -Arguments @("-c", "import sys; sys.stdout.write('%d.%d.%d' % sys.version_info[:3])")
    if ($result.Ok) { return $result.Output.Trim() }
    return "unknown"
}


function Test-Packages {
    param([string]$Exe, [string]$Imports)
    return (Invoke-Python -Exe $Exe -Arguments @("-c", $Imports)).Ok
}


function Get-MissingPackages {
    param([string]$Exe, [string]$Imports)
    $missing = @()
    foreach ($module in ($Imports -replace '^import\s+', '') -split ',\s*') {
        if (-not (Invoke-Python -Exe $Exe -Arguments @("-c", "import $module")).Ok) { $missing += $module }
    }
    return $missing
}


function Repair-Pip {
    <#  Make `-m pip` work, whatever state the installation is in.  #>
    param([string]$Exe)

    if ((Invoke-Python -Exe $Exe -Arguments @("-m", "pip", "--version")).Ok) {
        Write-Good "pip is present"
        return $true
    }

    Write-Warn "pip is missing from this Python - bootstrapping it"
    Write-Info "trying the bundled ensurepip module..."
    & $Exe -m ensurepip --upgrade --default-pip 2>&1 | ForEach-Object { Write-Info $_ }
    if ((Invoke-Python -Exe $Exe -Arguments @("-m", "pip", "--version")).Ok) {
        Write-Good "pip restored with ensurepip"
        return $true
    }

    Write-Info "ensurepip did not work; downloading the official get-pip.py..."
    $bootstrap = Join-Path $env:TEMP "get-pip.py"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $bootstrap
    }
    catch {
        Write-Warn "could not download get-pip.py: $($_.Exception.Message)"
        return $false
    }
    & $Exe $bootstrap 2>&1 | ForEach-Object { Write-Info $_ }
    Remove-Item -LiteralPath $bootstrap -ErrorAction SilentlyContinue

    if ((Invoke-Python -Exe $Exe -Arguments @("-m", "pip", "--version")).Ok) {
        Write-Good "pip restored with get-pip.py"
        return $true
    }
    Write-Warn "pip could not be restored for $Exe"
    return $false
}


function Install-Packages {
    param([string]$Exe)
    $packages = if ($Full) { @("-r", "requirements.txt") } else { $CorePackages }
    if ($Full) {
        Write-Warn "installing the full requirements, including PyTorch - this can take a while"
    }
    else {
        Write-Info "installing: $($CorePackages -join ', ')"
        Write-Info "(skipping stable-baselines3/PyTorch; only the older PPO milestone needs those - re-run with -Full for them)"
    }
    & $Exe -m pip install --upgrade --disable-pip-version-check @packages 2>&1 |
        ForEach-Object { Write-Info $_ }
    return (Test-Packages -Exe $Exe -Imports $RequiredImports)
}


# ---------------------------------------------------------------- find Python

Write-Host "Warehouse robot swarm - environment setup" -ForegroundColor White
Write-Host "Project: $Root" -ForegroundColor Gray

Write-Step "Looking for Python installations..."
$interpreters = Find-Interpreters

if (-not $interpreters -or $interpreters.Count -eq 0) {
    Write-Host "`nNo working Python was found on this machine." -ForegroundColor Red
    Write-Host "Install Python 3.12 from https://www.python.org/downloads/ and tick" -ForegroundColor Yellow
    Write-Host "'Add python.exe to PATH' on the first screen, then run this script again." -ForegroundColor Yellow
    Write-Host "`nOr, from an ordinary PowerShell window:" -ForegroundColor Yellow
    Write-Host "  winget install -e --id Python.Python.3.12" -ForegroundColor White
    exit 1
}

foreach ($exe in $interpreters) {
    $version = Get-PythonVersion -Exe $exe
    Write-Info ("{0,-9} {1}" -f $version, $exe)
}

Write-Step "Checking which one has this project's packages..."
$chosen = $null
foreach ($exe in $interpreters) {
    if (Test-Packages -Exe $exe -Imports $RequiredImports) {
        $chosen = $exe
        Write-Good "ready to use: $exe  (Python $(Get-PythonVersion -Exe $exe))"
        break
    }
    $missing = Get-MissingPackages -Exe $exe -Imports $RequiredImports
    Write-Info "$exe is missing: $($missing -join ', ')"
}

# ------------------------------------------------------------------ repair it

if (-not $chosen) {
    Write-Step "No interpreter has everything - repairing the best candidate..."
    foreach ($exe in $interpreters) {
        Write-Info "trying $exe (Python $(Get-PythonVersion -Exe $exe))"
        if (-not (Repair-Pip -Exe $exe)) { continue }
        if (Install-Packages -Exe $exe) {
            $chosen = $exe
            Write-Good "repaired and ready: $exe"
            break
        }
        Write-Warn "still incomplete after installing; trying the next interpreter"
    }
}

if (-not $chosen) {
    Write-Host "`nCould not prepare any Python installation automatically." -ForegroundColor Red
    Write-Host "The most reliable fix is a clean Python 3.12 from python.org," -ForegroundColor Yellow
    Write-Host "with 'Add python.exe to PATH' ticked during setup." -ForegroundColor Yellow
    exit 1
}

Set-Content -LiteralPath $CachePath -Value $chosen -Encoding ASCII
$env:PYTHONPATH = Join-Path $Root "src"

Write-Step "Verifying the project imports..."
$check = Invoke-Python -Exe $chosen -Arguments @("-c", "import warehouse_swarm, warehouse_swarm.erl; print('warehouse_swarm and the ERL package import cleanly')")
if (-not $check.Ok) {
    Write-Host "  $($check.Output)" -ForegroundColor Red
    exit 1
}
Write-Good $check.Output

# ---------------------------------------------------------------- run the task

$command = switch ($Task) {
    "fleet" { @("scripts\run_warehouse.py") }
    "fleet-train" { @("scripts\train_fleet.py", "--suite") }
    "fleet-eval" { @("scripts\evaluate_fleet.py") }
    "live" { @("scripts\run_live.py") }
    "erl" { @("scripts\run_simulation.py", "--controller", "erl", "--model", "models\warehouse_erl.npz") }
    "astar" { @("scripts\run_simulation.py", "--controller", "astar") }
    "train" { @("scripts\train_erl.py") }
    "evaluate" { @("scripts\evaluate_erl.py", "--model-path", "models\warehouse_erl.npz", "--robots", "10", "15", "20") }
    "plot" { @("scripts\plot_erl.py") }
    "test" { @("-m", "pytest", "-q") }
    "check" { $null }
}

if ($Task -eq "check") {
    Write-Step "Everything is ready. To run things yourself in a PowerShell window:"
    Write-Host "  `$env:PYTHONPATH = `"$Root\src`"" -ForegroundColor White
    Write-Host "  & `"$chosen`" scripts\run_simulation.py --controller erl --model models\warehouse_erl.npz" -ForegroundColor White
    exit 0
}

$arguments = @($command) + @($Rest | Where-Object { $_ -ne "--" })
Write-Step "Running: $Task"
Write-Info "$chosen $($arguments -join ' ')"
Write-Host ""

& $chosen @arguments
exit $LASTEXITCODE
