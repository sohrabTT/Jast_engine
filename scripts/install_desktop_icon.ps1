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
$shortcut.Arguments = '"' + $Launcher + '"'
$shortcut.WorkingDirectory = $Root
$shortcut.IconLocation = $Icon + ",0"
$shortcut.Description = "C299 Chat - local LFM3 1.7B chat"
$shortcut.WindowStyle = 1
$shortcut.Save()

Write-Output "Created shortcut: $ShortcutPath"
Write-Output "Target: $Pythonw `"$Launcher`""
Write-Output "Icon: $Icon"
