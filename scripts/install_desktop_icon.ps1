param(
    [string]$Pythonw = ""
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Launcher = Join-Path $Root "launch_chat.pyw"
$Icon = Join-Path $Root "assets\icon.ico"
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "C299 Chat.lnk"

if (-not (Test-Path -LiteralPath $Launcher)) { throw "launcher not found: $Launcher" }
if (-not (Test-Path -LiteralPath $Icon)) { throw "icon not found: $Icon" }

$LocalPythonw = Join-Path $Root "runtime\python\pythonw.exe"
$UseLocalRuntime = $false
if (-not $Pythonw -and (Test-Path -LiteralPath $LocalPythonw)) {
    $Pythonw = $LocalPythonw
    $UseLocalRuntime = $true
}
if (-not $UseLocalRuntime -and (Test-Path -LiteralPath $LocalPythonw)) {
    $UseLocalRuntime = [System.IO.Path]::GetFullPath($Pythonw) -ieq [System.IO.Path]::GetFullPath($LocalPythonw)
}

if (-not $Pythonw) {
    $cmd = Get-Command pythonw.exe -ErrorAction SilentlyContinue
    if ($cmd) {
        $Pythonw = $cmd.Source
    } else {
        $py = Get-Command python.exe -ErrorAction SilentlyContinue
        if (-not $py) { throw "pythonw.exe not found; pass -Pythonw <path>" }
        $Pythonw = Join-Path (Split-Path -Parent $py.Source) "pythonw.exe"
    }
}
if (-not (Test-Path -LiteralPath $Pythonw)) { throw "pythonw not found: $Pythonw" }

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($ShortcutPath)
$shortcut.TargetPath = $Pythonw
$ShortcutArguments = '"' + $Launcher + '"'
if ($UseLocalRuntime) {
    $ShortcutArguments = '-s ' + $ShortcutArguments
}
$shortcut.Arguments = $ShortcutArguments
$shortcut.WorkingDirectory = $Root
$shortcut.IconLocation = $Icon + ",0"
$shortcut.Description = "C299 Chat - local LFM3 1.7B chat"
$shortcut.WindowStyle = 1
$shortcut.Save()

Write-Output "Created shortcut: $ShortcutPath"
Write-Output "Target: $Pythonw $ShortcutArguments"
Write-Output "Icon: $Icon"
