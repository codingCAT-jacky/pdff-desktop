param([string]$Python = '.venv\Scripts\python.exe')

$ErrorActionPreference = 'Stop'
$originalCacheDir = $env:PYINSTALLER_CONFIG_DIR
Push-Location -LiteralPath $PSScriptRoot
try {
    $pythonPath = (Resolve-Path -LiteralPath $Python).Path
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $PSScriptRoot 'build\pyinstaller-cache'
    $packagingArgs = @(
        '--clean', '--onedir', '--windowed', '--name', 'PDFF-Desktop',
        '--collect-submodules', 'pydicom.pixels.decoders',
        '--collect-all', 'pylibjpeg', '--collect-all', 'libjpeg',
        '--collect-all', 'openjpeg', '--collect-all', 'jpeg_ls',
        '--copy-metadata', 'pylibjpeg-libjpeg', '--copy-metadata', 'pylibjpeg-openjpeg',
        'windows_entry.py'
    )
    & $pythonPath -m PyInstaller @packagingArgs
    if ($LASTEXITCODE -ne 0) {
        throw 'PyInstaller failed.'
    }
    Write-Output 'Open dist\PDFF-Desktop\PDFF-Desktop.exe. Place both checkpoints in the models folder next to the executable.'
} finally {
    $env:PYINSTALLER_CONFIG_DIR = $originalCacheDir
    Pop-Location
}
