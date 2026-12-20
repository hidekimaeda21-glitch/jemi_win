@echo off
setlocal EnableDelayedExpansion
set "PYTHONUTF8=1"
cd /d "%~dp0"

echo ============================================================
echo   ジェミWIN (jemi_win) 即PAT WIN5 自動購入ランチャー
echo ============================================================
echo.

REM --- .env の存在確認と作成案内 ---
if not exist ".env" (
    echo [案内] リポジトリ直下に .env ファイルが見つかりません。
    echo.
    echo   ブラウザプレビュー確認や実発注を行う場合は、以下の手順で .env を作成してください:
    echo     1. .env.example をコピーしてファイル名を「.env」に変更
    echo     2. メモ帳などで開き、即PATの認証情報4点と MAX_WIN5_YEN を入力して保存
    echo        - SOKUPAT_INET_ID=...
    echo        - SOKUPAT_SUBSCRIBER_NO=...
    echo        - SOKUPAT_PIN=...
    echo        - SOKUPAT_PARS_NO=...
    echo        - MAX_WIN5_YEN=4800
    echo   ※ .env は .gitignore 登録済みのため GitHub には公開されません。
    echo   ※ ドライラン模擬検算（モード1）は .env 未作成でも実行できます。
    echo.
)

REM --- Python 実行環境の自動検出 ---
set "PYTHON_CMD="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_CMD=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PYTHON_CMD=venv\Scripts\python.exe"
) else (
    where py >nul 2>&1
    if !errorlevel! equ 0 (
        set "PYTHON_CMD=py -3"
    ) else (
        where python >nul 2>&1
        if !errorlevel! equ 0 (
            set "PYTHON_CMD=python"
        )
    )
)

if "%PYTHON_CMD%"=="" (
    echo [エラー] Python が見つかりません。Python 3.11 以上をインストールしてください。
    echo.
    pause
    exit /b 1
)

REM --- 1. git pull で最新予想を取り込むか選択 ---
echo [1/4] 最新の予想データ（docs\data\win5_prediction.json）を git pull で取り込みますか？
echo   1: はい（git pull を実行 / 推奨）
echo   2: いいえ（現在のローカル予想のまま進む）
set "PULL_CHOICE=1"
set /p "PULL_CHOICE=選択 [既定=1]: "
if "%PULL_CHOICE%"=="1" (
    echo.
    echo git pull を実行しています...
    git pull
    if errorlevel 1 (
        echo [警告] git pull に失敗しました。ローカルの既存予想データで続行します。
    )
)
echo.

REM --- 2. プラン選択 ---
echo [2/4] 戦略プランを選択してください:
echo   1: balance     （バランス最適化・的中率と期待値の両立 / 既定）
echo   2: solid       （堅実・的中優先）
echo   3: high_payout （高配当・一撃狙い・キャリーオーバー時推奨）
set "PLAN_CHOICE=1"
set /p "PLAN_CHOICE=選択 [既定=1]: "

set "PLAN=balance"
if "%PLAN_CHOICE%"=="2" set "PLAN=solid"
if "%PLAN_CHOICE%"=="3" set "PLAN=high_payout"
echo   → 選択プラン: %PLAN%
echo.

REM --- 3. 予算上限入力 ---
echo [3/4] 予算上限（円・100円単位）を入力してください（例: 3200 / 4800）:
set "BUDGET=3200"
set /p "BUDGET=予算上限 [既定=3200]: "
if "%BUDGET%"=="" set "BUDGET=3200"
echo   → 予算上限: %BUDGET% 円
echo.

REM --- 4. 実行モード選択 ---
echo [4/4] 実行モードを選択してください:
echo   1: ドライラン模擬検算（安全・実発注なし / 既定）
echo   2: ブラウザプレビュー確認（--preview-browser・確定画面で一時停止・購入なし）
echo   3: 実発注（--live --confirm-live・最終確認あり）
set "MODE_CHOICE=1"
set /p "MODE_CHOICE=選択 [既定=1]: "
echo.

set "MODE_ARGS="
if "%MODE_CHOICE%"=="2" (
    if not exist ".env" (
        echo [停止] ブラウザプレビューには .env ファイルが必要です。.env.example をコピーして設定してください。
        echo.
        pause
        exit /b 1
    )
    set "MODE_ARGS=--preview-browser"
    echo [モード] ブラウザプレビュー確認を実行します（購入確定は押しません）。
) else if "%MODE_CHOICE%"=="3" (
    if not exist ".env" (
        echo [停止] 実発注には .env ファイルが必要です。.env.example をコピーして設定してください。
        echo.
        pause
        exit /b 1
    )
    echo ============================================================
    echo   [最終確認] 即PAT へ実発注を行います！
    echo   プラン  : %PLAN%
    echo   予算上限: %BUDGET% 円
    echo ============================================================
    set "LIVE_ACK="
    set /p "LIVE_ACK=本当に実発注を実行する場合は BUY と入力してください（その他で中止）: "
    if /i not "!LIVE_ACK!"=="BUY" (
        echo.
        echo [中止] 実発注をキャンセルしました。
        echo.
        pause
        exit /b 0
    )
    set "MODE_ARGS=--live --confirm-live"
    echo [モード] 実発注を実行します...
) else (
    echo [モード] ドライラン模擬検算（DRY_RUN=True）を実行します...
)

echo.
echo 実行コマンド: %PYTHON_CMD% scripts\buy_sokupat_jemi_win.py --plan %PLAN% --budget %BUDGET% %MODE_ARGS%
echo ------------------------------------------------------------
%PYTHON_CMD% scripts\buy_sokupat_jemi_win.py --plan %PLAN% --budget %BUDGET% %MODE_ARGS%
set "EXIT_CODE=%errorlevel%"
echo ------------------------------------------------------------
if "%EXIT_CODE%"=="0" (
    echo [完了] 処理は正常終了しました（終了コード: 0）。
) else (
    echo [終了] エラーまたは安全停止で終了しました（終了コード: %EXIT_CODE%）。
    echo        ブラウザエラー時は data\sokupat_debug\ 内のスクリーンショットを確認してください。
)
echo.
pause
exit /b %EXIT_CODE%
