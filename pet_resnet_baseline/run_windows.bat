@echo off
chcp 65001 >nul
echo ========================================================================
echo   Oxford-IIIT Pet 细粒度识别 - 角色 1（数据与基线负责人）一键运行脚本
echo ========================================================================
echo.
echo [提示] 请确保当前终端已激活你 D:\deeplearning 中的 PyTorch 环境！
echo        例如先执行: conda activate your_pytorch_env  或激活 venv
echo.

cd /d "%~dp0"

echo [检查] 正在验证 Python 与 PyTorch CUDA 环境...
python -c "import torch, torchvision; print('PyTorch:', torch.__version__, '| Torchvision:', torchvision.__version__, '| CUDA可用:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if errorlevel 1 (
    echo [错误] 未检测到可用的 PyTorch 环境，请先在终端激活你的 PyTorch 环境后再运行本脚本。
    pause
    exit /b 1
)

echo.
echo [开始] 启动全部 6 步流程（ResNet-50, 20 epochs, batch_size=32）...
python run_all.py --arch resnet50 --epochs 20 --batch-size 32

if errorlevel 1 (
    echo.
    echo [失败] 运行过程中出现错误，请检查上方日志输出。
    pause
    exit /b 1
)

echo.
echo [完成] 所有交付物与交接报告已生成至 outputs\ 目录！
pause
