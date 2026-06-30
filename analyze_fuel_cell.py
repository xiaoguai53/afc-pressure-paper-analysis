import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Button
import matplotlib
import tkinter as tk
from tkinter import filedialog
import os
import ctypes

# --- 1. 环境优化配置 ---
# 解决 Windows 下高分屏模糊问题
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

# 自动适配中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


class UltimateFuelCellAnalyzer:
    def __init__(self):
        # 弹出文件选择
        root = tk.Tk()
        root.withdraw()
        self.file_path = filedialog.askopenfilename(title="选择压敏纸照片 (建议 50MP)")
        if not self.file_path: return

        print(f"正在读取图像: {os.path.basename(self.file_path)} ...")
        self.raw_img = cv2.imread(self.file_path)
        if self.raw_img is None:
            print("错误：无法读取图片，请检查路径。")
            return

        # 转换为 RGB 和灰度
        self.raw_rgb = cv2.cvtColor(self.raw_img, cv2.COLOR_BGR2RGB)
        self.gray_img = cv2.cvtColor(self.raw_img, cv2.COLOR_BGR2GRAY)

        # 设置交互布局
        self.fig = plt.figure(figsize=(16, 9))
        self.ax_orig = plt.subplot(1, 3, 1)
        self.ax_res = plt.subplot(1, 3, 2)
        self.ax_hist = plt.subplot(1, 3, 3)
        plt.subplots_adjust(bottom=0.2, wspace=0.3)

        # 初始显示
        self.ax_orig.imshow(self.raw_rgb)
        self.ax_orig.set_title("1. 鼠标拉框：选择反应区")

        self.res_plot = self.ax_res.imshow(np.zeros((100, 100)), cmap='gray')
        self.ax_res.set_title("2. 实时二值化结果")
        self.ax_res.axis('off')

        self.ax_hist.set_title("3. 局部灰度直方图 (Otsu)")
        self.ax_hist.set_xlabel("灰度 (0-深, 255-浅)")
        self.ax_hist.set_ylabel("像素频数")

        # 矩形选择器：采用最稳健的参数组合
        self.RS = RectangleSelector(
            self.ax_orig, self.onselect,
            useblit=True,
            button=[1],
            minspanx=10, minspany=10,
            interactive=True,
            props=dict(facecolor='red', edgecolor='white', alpha=0.3, fill=True)
        )

        # 确认按钮
        ax_btn = plt.axes([0.45, 0.05, 0.1, 0.05])
        self.btn = Button(ax_btn, '确认并导出数据', color='lightgray', hovercolor='skyblue')
        self.btn.on_clicked(self.save_current_data)

        self.current_stats = None
        print("系统已就绪！请在左侧原图中拖动鼠标。")
        plt.show()

    def onselect(self, eclick, erelease):
        """核心算法逻辑步骤"""
        # 获取坐标并防止越界
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        x1, x2 = sorted([max(0, x1), min(self.gray_img.shape[1], x2)])
        y1, y2 = sorted([max(0, y1), min(self.gray_img.shape[0], y2)])

        # 1. 提取局部 ROI
        roi = self.gray_img[y1:y2, x1:x2]
        if roi.size < 100: return

        # 2. 执行 Otsu 算法计算阈值
        # 接触面积占比 (CAR) 计算公式:
        # $$CAR (\%) = \frac{\text{Contact Pixels}}{\text{Total ROI Pixels}} \times 100$$
        ret, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 3. 计算数据
        car = (np.count_nonzero(thresh) / thresh.size) * 100

        # 4. 更新可视化
        self.res_plot.set_data(thresh)
        self.res_plot.set_extent([0, thresh.shape[1], thresh.shape[0], 0])
        self.ax_res.set_title(f"实时分析\n接触面积占比: {car:.2f}%")

        # 5. 更新直方图
        self.ax_hist.clear()
        self.ax_hist.hist(roi.ravel(), bins=64, color='gray', alpha=0.6)
        self.ax_hist.axvline(ret, color='red', linestyle='--', label=f'Otsu阈值: {int(ret)}')
        self.ax_hist.set_title(f"区域灰度分布 (T={int(ret)})")
        self.ax_hist.legend()

        self.current_stats = {
            "CAR": car,
            "Threshold": ret,
            "ROI_Pixels": thresh.size,
            "Coord": (y1, y2, x1, x2)
        }
        self.fig.canvas.draw_idle()

    def save_current_data(self, event):
        if self.current_stats:
            print("\n" + ">>>" * 10)
            print(f"【分析成功锁定】")
            print(f"选择区域: {self.current_stats['Coord']}")
            print(f"接触面积占比 (CAR): {self.current_stats['CAR']:.2f}%")
            print(f"Otsu 自动分割阈值: {int(self.current_stats['Threshold'])}")
            print(f"总计像素样本量: {self.current_stats['ROI_Pixels']}")
            print(">>>" * 10)
        else:
            print("请先划定有效的分析区域。")


if __name__ == "__main__":
    UltimateFuelCellAnalyzer()