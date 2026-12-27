# Сборка автономного SuperKarta.exe (Windows, PyInstaller).
# Запуск из папки проекта:  .\scripts\build_exe.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Нет .venv. Сначала запустите run.py или создайте окружение: python -m venv .venv"
}
& $py -m pip show pyinstaller *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Устанавливаю PyInstaller…"
    & $py -m pip install --disable-pip-version-check -r requirements-build.txt
    if ($LASTEXITCODE -ne 0) { throw "Не удалось установить PyInstaller" }
}

& $py -m PyInstaller --noconfirm --clean SuperKarta.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller завершился с ошибкой" }

$exe = Join-Path $root "dist\SuperKarta.exe"
if (-not (Test-Path $exe)) { throw "Не найден $exe" }
$sizeMb = [math]::Round((Get-Item $exe).Length / 1MB, 1)
Write-Host "Готово: $exe ($sizeMb МБ)"
