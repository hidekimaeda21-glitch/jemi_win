@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   ジェミWIN デスクトップショートカット作成ツール
echo ============================================================
echo.

set "WORK_DIR=%~dp0"
set "TARGET_BAT=%~dp0run_jemi_win_buy.bat"
if not exist "%TARGET_BAT%" (
    echo [エラー] run_jemi_win_buy.bat が同じフォルダに見つかりません。
    echo.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'Stop'; " ^
  "$desktop = [Environment]::GetFolderPath('Desktop'); " ^
  "$lnkPath = Join-Path $desktop 'ジェミWIN 即PAT購入.lnk'; " ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$sc = $ws.CreateShortcut($lnkPath); " ^
  "$sc.TargetPath = $env:TARGET_BAT; " ^
  "$sc.WorkingDirectory = $env:WORK_DIR; " ^
  "$sc.Description = 'ジェミWIN (jemi_win) 即PAT WIN5 自動購入ランチャー'; " ^
  "$sc.Save(); " ^
  "Write-Host ('[完了] デスクトップにショートカットを作成しました: ' + $lnkPath)"

set "EXIT_CODE=%errorlevel%"
if "%EXIT_CODE%"=="0" (
    echo.
    echo 今後はデスクトップの「ジェミWIN 即PAT購入」をダブルクリックして起動できます。
) else (
    echo.
    echo [エラー] ショートカットの作成に失敗しました。
)
echo.
pause
exit /b %EXIT_CODE%
