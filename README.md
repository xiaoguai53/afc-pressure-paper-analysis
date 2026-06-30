# AFC/PEMFC 压敏纸图像分析

本目录包含基于 OpenCV、Otsu 阈值和 Matplotlib 交互 ROI 的压敏纸图像分析脚本，用于评估燃料电池接触压力分布和均匀性。

## 推荐入口

中文科研报告界面：

```powershell
python afc-final.py
```

英文期刊风格界面：

```powershell
python eng-afc.py
```

运行后选择压敏纸照片，在图窗中框选反应区 ROI，再点击保存按钮导出分析图和参数 CSV。

## 主要脚本

- `afc-final.py`：中文 2x2 分析面板，导出 300 DPI PNG 和 UTF-8-SIG CSV。
- `eng-afc.py`：英文界面和期刊风格参数标签。
- `afc.py`、`analyze_fuel_cell.py`、`analyze_fuel_cell2.py`：历史探索脚本，保留用于追溯。

## 依赖

依赖已纳入工作区统一环境：

- `opencv-python`
- `numpy`
- `matplotlib`
- Windows 自带 `tkinter`

## 输出

脚本默认把结果保存到所选图片所在目录：

- `*_Analysis_YYYYMMDD_HHMMSS.png`
- `*_Params_YYYYMMDD_HHMMSS.csv`

## 维护规则

- 不再维护本目录旧 `.venv`，统一使用 `D:\project\.venv`。
- 原始压敏纸照片不要放入 Git；仅保留必要示例图和处理脚本。
- 调整阈值、滤波核或压力指标时，需要在 README 或脚本注释中记录口径变化。
