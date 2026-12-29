# Builds dist\UMI-Checker-Setup.exe. Needs uv (https://docs.astral.sh/uv/); the C# compiler is part of Windows.
param([string]$Uv = 'uv')
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot; $dist = Join-Path $here 'dist'; $app = Join-Path $dist 'app'
$net = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
function Invoke-Checked([string]$Program, [string[]]$Arguments) { & $Program @Arguments; if ($LASTEXITCODE) { throw "$Program ended with code $LASTEXITCODE" } }
function Build-Program([string]$Out, [string[]]$Sources, [string[]]$Resources) {
    $refs = 'PresentationFramework,PresentationCore,WindowsBase,System.Xaml,System.Web.Extensions,System.Windows.Forms,System.Drawing,UIAutomationTypes,Microsoft.CSharp,System.Core,System.IO.Compression,System.IO.Compression.FileSystem'
    $refs = ($refs -split ',' | ForEach-Object { "$_.dll" }) -join ','
    Invoke-Checked "$net\csc.exe" (@('/nologo', '/target:winexe', '/platform:x64', '/optimize+', '/codepage:65001', "/out:$Out", "/win32icon:$here\src\icon.ico", "/lib:$net,$net\WPF", "/r:$refs") + $Resources + $Sources)
}
if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
New-Item -ItemType Directory $app | Out-Null

Build-Program "$app\UMI Checker.exe" @("$here\src\UmiChecker.cs", "$here\src\Uninstaller.cs") @("/resource:$here\src\icon.ico,icon.ico", "/resource:$here\src\Window.xaml,Window.xaml")
Copy-Item "$here\umi-calibration-check" $app -Recurse

# A Python of its own, so that the app needs nothing else on the computer
Invoke-Checked $Uv @('python', 'install', '--no-bin', '--no-registry', '3.12')
$python = & $Uv python find --managed-python 3.12; if ($LASTEXITCODE) { throw 'No Python 3.12' }
Copy-Item (Split-Path (Get-Item $python).FullName) "$app\runtime" -Recurse
Invoke-Checked $Uv @('pip', 'install', '--python', "$app\runtime\python.exe", '--break-system-packages', '--link-mode', 'copy', '-r', "$here\requirements.txt")
# Leave out what only developers use
foreach ($part in 'include', 'libs', 'tcl', 'Scripts', 'Lib\test', 'Lib\idlelib', 'Lib\tkinter', 'Lib\ensurepip', 'Lib\turtledemo', 'Lib\site-packages\pip', 'Lib\site-packages\pyarrow\include', 'Lib\site-packages\pyarrow\tests') {
    if (Test-Path "$app\runtime\$part") { Remove-Item "$app\runtime\$part" -Recurse -Force }
}
Get-ChildItem "$app\runtime" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Get-ChildItem "$app\runtime\Lib\site-packages" -Recurse -File -Filter *.lib | Remove-Item -Force

Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$zip = "$dist\app.zip"
$archive = [IO.Compression.ZipFile]::Open($zip, 'Create')
foreach ($file in [IO.Directory]::GetFiles($app, '*', 'AllDirectories')) {
    [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file, $file.Substring($app.Length + 1).Replace('\', '/'), 'Optimal')
}
$archive.Dispose()
$setup = "$dist\UMI-Checker-Setup.exe"
Build-Program $setup @("$here\src\Setup.cs", "$here\src\Uninstaller.cs") @("/resource:$here\src\icon.ico,icon.ico")
$out = [IO.File]::Open($setup, 'Append'); $in = [IO.File]::OpenRead($zip)
try { $in.CopyTo($out); $out.Write([BitConverter]::GetBytes([long]$in.Length), 0, 8); $out.Write([Text.Encoding]::ASCII.GetBytes('UMISETUP'), 0, 8) } finally { $in.Dispose(); $out.Dispose() }
Remove-Item $zip
"Built $setup, $([math]::Round((Get-Item $setup).Length / 1MB)) MB"
