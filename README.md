# 智能车图像离线调试

项目用于处理赛道图片，提取左右边线、中线和转向中心，并生成标注图像。代码及测试资料保持在项目目录中。

## 已配置环境

Windows 下的 C++ 工具链位于 `C:\Users\innovation\smartcar-tools\msys64\ucrt64\bin`，包含 GCC 16.2.0、CMake 4.5.0、Ninja 1.13.2 和 OpenCV 5.0.0。独立 CMake 程序已验证 OpenCV 图片读取、处理和写出。

在 PowerShell 中临时启用工具链：

```powershell
$env:PATH = 'C:\Users\innovation\smartcar-tools\msys64\ucrt64\bin;' + $env:PATH
```

## 附加图像测试

`input/附加图像（圆环、障碍物、十字路口）/附加图像/` 中的图片已有一轮处理结果，保存在 `output/2026-11-17_附加图像/`。输出图中红色是左边线、绿色是右边线、蓝色是中线；逐帧数据见同目录 `results.csv`。

该轮使用独立测试驱动，运行时从项目根目录执行：

```powershell
$env:SC_DEPS = "$env:TEMP\smartcar_cv2_20261117"
& 'C:\Users\innovation\miniconda3\python.exe' 'output/2026-11-17_附加图像/run_test.py'
```

依赖为 Python 3.8、OpenCV Python headless 4.10.0.84 和 NumPy 1.24.4。脚本使用该轮生成的 DLL，会覆盖同名输出；重新运行前请先保留需要的结果。

## 文档

- [AI 协作规则](CLAUDE.md)
- [测试轮次与交接](docs/03_数据与测试/测试轮次索引.md)
- [项目进展与决策](docs/04_决策与进展/当前进展与待办.md)
- [版本与轮次管理](docs/04_决策与进展/版本与轮次管理.md)

## 版本与结果

代码用本地 Git 管理，主分支 `main` 保存已确认的基线；实验在独立分支进行。输出图像不进仓库，每轮结果放在 `output/YYYY-MM-DD_主题/`。详见 [版本与轮次管理](docs/04_决策与进展/版本与轮次管理.md)。
