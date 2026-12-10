@echo off
chcp 65001 >nul
echo ========================================================================
echo   一键初始化并推送本项目到 https://github.com/Eyre4823/pet-resnet-baseline
echo ========================================================================
echo.
echo [前提] 请先在 GitHub 页面点击 New repository 创建空公开仓库：
echo        Repository name: pet-resnet-baseline
echo        Visibility: Public
echo        (注意：不要勾选 Add a README file，保持空仓库即可一键推送)
echo.
pause

cd /d "%~dp0"

git init
git branch -M main
git add .
git commit -m "feat: initialize Oxford-IIIT Pet ResNet baseline project (Role 1)"
git remote remove origin 2>nul
git remote add origin https://github.com/Eyre4823/pet-resnet-baseline.git
git push -u origin main

if errorlevel 1 (
    echo.
    echo [提示] 推送失败时，请检查是否已在 GitHub 创建空仓库 pet-resnet-baseline，或检查 Git 登录凭据/网络代理。
    pause
    exit /b 1
)

echo.
echo [完成] 已成功推送至 https://github.com/Eyre4823/pet-resnet-baseline !
pause
