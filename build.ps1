# Builds Reelcut:  dist\Reelcut\  (the program)  and  dist\Reelcut-Setup-<version>.exe  (the installer)
#
# Needs: the Python environment (.venv, with pyinstaller from requirements.txt), the helpers in
# runtime\ (python tools\get_runtime.py) and, for the installer, Inno Setup 6.
#   -NoInstaller   build only the program folder
#   -Check CLIP    afterwards, run the built program's self-check with this clip
param([switch]$NoInstaller, [string]$Check)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$version = (& $py -c "import sys; sys.path.insert(0, '.'); from reelcut import version; print(version.VERSION)").Trim()
$dist = Join-Path $PSScriptRoot 'dist\Reelcut'
Write-Host "Building Reelcut $version"

foreach ($need in 'runtime\ollama\ollama.exe', 'runtime\ffmpeg\bin\ffmpeg.exe', 'runtime\ffmpeg\bin\ffprobe.exe') {
    if (-not (Test-Path $need)) { throw "$need is missing: run  python tools\get_runtime.py  first" }
}

# 1. The program folder (with product name and version shown in Windows file properties)
New-Item -ItemType Directory -Force build | Out-Null
& $py tools\make_version_info.py build\version_info.txt
if ($LASTEXITCODE -ne 0) { throw "version information failed" }
& $py -m PyInstaller --noconfirm --clean --windowed --name Reelcut `
    --icon reelcut\reelcut.ico `
    --version-file build\version_info.txt `
    --add-data "reelcut\freepd.json;reelcut" `
    --add-data "reelcut\cc0.json;reelcut" `
    --add-data "reelcut\credited.json;reelcut" `
    --add-data "reelcut\reelcut.ico;reelcut" `
    --exclude-module tkinter --exclude-module matplotlib --exclude-module scipy `
    Reelcut.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# OpenCV brings its own 25+ MB FFmpeg library; Reelcut never reads video through OpenCV.
Get-ChildItem $dist\_internal -Recurse -Filter 'opencv_videoio_ffmpeg*.dll' | Remove-Item -Force

# 2. The helpers. Ollama: everything but its Vulkan libraries (for graphics cards other than
# NVIDIA's, which Reelcut doesn't support). Both CUDA versions stay: Ollama picks the one that
# suits the graphics card's driver. FFmpeg: only the two programs Reelcut runs, and its licence.
$rt = Join-Path $dist 'runtime'
robocopy runtime\ollama "$rt\ollama" /E /XD vulkan /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "copying Ollama failed" }
New-Item -ItemType Directory -Force "$rt\ffmpeg\bin" | Out-Null
Copy-Item -Force runtime\ffmpeg\bin\ffmpeg.exe, runtime\ffmpeg\bin\ffprobe.exe "$rt\ffmpeg\bin"
Copy-Item -Force runtime\ffmpeg\LICENSE.txt "$rt\ffmpeg"
$global:LASTEXITCODE = 0

Copy-Item -Force package\README.txt $dist\README.txt
Copy-Item -Force LICENSE $dist\LICENSE.txt
& $py tools\make_notices.py $dist\THIRD-PARTY-NOTICES.txt $dist
if ($LASTEXITCODE -ne 0) { throw "licence notices failed" }

# 3. Privacy check: no personal details may end up in what is shipped. Checked for: this Windows
# user name, and any words (one per line) in privacy-words.txt next to this script, a private file
# that is never uploaded.
$personal = @($env:USERNAME)
$wordsFile = Join-Path $PSScriptRoot 'privacy-words.txt'
if (Test-Path $wordsFile) { $personal += Get-Content $wordsFile | ForEach-Object { $_.Trim() } | Where-Object { $_ } }
$found = @()
$shipped = @(Get-ChildItem reelcut -Recurse -File -Include *.py, *.json) + @(Get-ChildItem $dist -File) +
           @(Get-ChildItem package -File) + @(Get-ChildItem installer -File)
foreach ($f in $shipped) {
    $text = [IO.File]::ReadAllText($f.FullName, [Text.Encoding]::GetEncoding(28591))
    foreach ($p in $personal) { if ($text.IndexOf($p, [StringComparison]::OrdinalIgnoreCase) -ge 0) { $found += "$($f.Name): '$p'" } }
}
if ($found) { throw "Personal details found in shipped files: $($found -join '; ')" }
Write-Host "Privacy check passed"

# 4. Does the built program work? First the question every update asks the version it has just
# installed (reelcut/update.py): a version that says no is taken back on every PC it reaches. Then
# all its parts: its own AI engine, FFmpeg, the music lists, the player...
$p = Start-Process -FilePath "$dist\Reelcut.exe" -ArgumentList '--can-start' -PassThru
$null = $p.Handle                    # (without this PowerShell forgets the exit code)
if (-not $p.WaitForExit(180000)) { $p.Kill(); throw "The built program can't start: no answer in 3 minutes" }
if ($p.ExitCode -ne 0) { throw "The built program can't start (see logs\reelcut.log in the .reelcut folder)" }
Write-Host "The built program can start"
if ($Check) {
    $report = Join-Path $PSScriptRoot 'build\self-check.txt'
    $p = Start-Process -FilePath "$dist\Reelcut.exe" -ArgumentList '--self-check', "`"$report`"", "`"$Check`"" -Wait -PassThru
    Get-Content $report | Write-Host
    if ($p.ExitCode -ne 0) { throw "The built program's self-check failed" }
}

# 5. The installer (needs Inno Setup 6)
if ($NoInstaller) { exit 0 }
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
          "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    Write-Warning "Inno Setup 6 is not installed, so no Setup.exe was made (the program folder is ready)."
    exit 0
}
& $iscc /Q "/DAppVersion=$version" installer\reelcut.iss
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
Write-Host "Built: $(Resolve-Path "dist\Reelcut-Setup-$version.exe")"
