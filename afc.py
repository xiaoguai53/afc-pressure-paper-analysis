import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Button
import tkinter as tk
from tkinter import filedialog
import os
import ctypes

# 解决 Windows 高分屏模糊与中文字体显示
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class FuelCellPressureAnalyzer:
    def __init__(self):
        root = tk.Tk()
        root.withdraw()
        self.file_path = filedialog.askopenfilename(title="选择压敏纸照片 (推荐平幅扫描件)")
        if not self.file_path: return

        print(f"正在读取图像: {os.path.basename(self.file_path)} ...")
        self.raw_img = cv2.imread(self.file_path)
        if self.raw_img is None:
            print("错误：无法读取图片。")
            return

        # 1. 核心纠错：不使用粗暴的灰度转换，而是提取并分离通道
        # 富士压敏纸显色为洋红(Magenta)，吸收绿光最强。绿通道越暗，压力越大。
        self.green_channel = self.raw_img[:, :, 1]
        self.raw_rgb = cv2.cvtColor(self.raw_img, cv2.COLOR_BGR2RGB)

        # 设置高级交互布局 (2x2)
        self.fig = plt.figure(figsize=(16, 10))
        self.ax_orig = plt.subplot(2, 2, 1)  # 原图与选区
        self.ax_heat = plt.subplot(2, 2, 2)  # 压力热力图
        self.ax_hist = plt.subplot(2, 2, 3)  # 压力强度直方图
        self.ax_prof = plt.subplot(2, 2, 4)  # 空间轮廓(流道脊部压力对比)
        plt.subplots_adjust(bottom=0.15, hspace=0.3, wspace=0.2)

        self.ax_orig.imshow(self.raw_rgb)
        self.ax_orig.set_title("1. 框选反应区 (包含多个流道)")

        # 占位图
        self.heat_plot = self.ax_heat.imshow(np.zeros((100, 100)), cmap='jet', vmin=0, vmax=255)
        self.fig.colorbar(self.heat_plot, ax=self.ax_heat, fraction=0.046, pad=0.04, label="相对压力强度")
        self.ax_heat.set_title("2. 压力分布热力图")
        self.ax_heat.axis('off')

        self.RS = RectangleSelector(
            self.ax_orig, self.onselect,
            useblit=True, button=[1], minspanx=20, minspany=20,
            interactive=True, props=dict(facecolor='red', edgecolor='white', alpha=0.3, fill=True)
        )

        ax_btn = plt.axes([0.45, 0.02, 0.1, 0.05])
        self.btn = Button(ax_btn, '导出数据分析报告', color='lightgray', hovercolor='skyblue')
        self.btn.on_clicked(self.save_current_data)

        self.current_stats = None
        print("系统已就绪！请在左上角原图中框选包含多个流道的区域。")
        plt.show()

    def onselect(self, eclick, erelease):
        """核心算法逻辑：从二值化升级为连续压力场分析"""
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        x1, x2 = sorted([max(0, x1), min(self.green_channel.shape[1], x2)])
        y1, y2 = sorted([max(0, y1), min(self.green_channel.shape[0], y2)])

        roi_green = self.green_channel[y1:y2, x1:x2]
        if roi_green.size < 400: return

        # 1. 预处理：中值滤波消除压敏纸微胶囊颗粒噪点
        roi_filtered = cv2.medianBlur(roi_green, 5)

        # 2. 压力映射：反相绿通道。值越大（越亮），代表原始绿通道越暗，即压力越大
        pressure_map = 255 - roi_filtered

        # 3. 接触区提取 (Otsu仅用于区分“接触”与“未接触”的背景)
        ret, contact_mask = cv2.threshold(roi_filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 提取有效接触区域内的压力值
        active_pressure_pixels = pressure_map[contact_mask == 255]

        if len(active_pressure_pixels) == 0:
            return

        # 4. 核心指标计算
        car = (np.count_nonzero(contact_mask) / contact_mask.size) * 100
        mean_pressure = np.mean(active_pressure_pixels)
        std_pressure = np.std(active_pressure_pixels)
        # 变异系数 COV (越低越均匀)
        cov = std_pressure / mean_pressure if mean_pressure > 0 else 0

        # --- 可视化更新 ---
        # 热力图展示（只显示接触区域，背景置为0）
        heatmap_display = cv2.bitwise_and(pressure_map, pressure_map, mask=contact_mask)
        self.heat_plot.set_data(heatmap_display)
        self.heat_plot.set_extent([0, heatmap_display.shape[1], heatmap_display.shape[0], 0])
        self.ax_heat.set_title(f"压力热力图 | 变异系数(COV): {cov:.3f}")

        # 压力直方图 (反映压力的集中程度)
        self.ax_hist.clear()
        self.ax_hist.hist(active_pressure_pixels, bins=50, color='coral', alpha=0.7, edgecolor='black')
        self.ax_hist.axvline(mean_pressure, color='blue', linestyle='dashed', linewidth=2,
                             label=f'平均强度: {mean_pressure:.1f}')
        self.ax_hist.set_title("3. 有效接触区压力强度分布")
        self.ax_hist.set_xlabel("相对压力强度 (0-255)")
        self.ax_hist.set_ylabel("像素频数")
        self.ax_hist.legend()

        # 空间轮廓图 (X轴方向的柱状平均值，反映流道分布)
        self.ax_prof.clear()
        # 计算每一列的平均压力（仅计算接触像素）
        col_means = np.sum(heatmap_display, axis=0) / (np.sum(contact_mask == 255, axis=0) + 1e-5)
        self.ax_prof.plot(col_means, color='purple', linewidth=1.5)
        self.ax_prof.set_title("4. 垂直方向流道压力均值剖面 (宏观装配倾斜)")
        self.ax_prof.set_xlabel("X 坐标 (像素)")
        self.ax_prof.set_ylabel("平均相对压力")
        self.ax_prof.grid(True, linestyle='--', alpha=0.6)

        self.current_stats = {
            "CAR": car,
            "Mean_Pressure": mean_pressure,
            "Std_Pressure": std_pressure,
            "COV": cov,
            "Coord": (y1, y2, x1, x2)
        }
        self.fig.canvas.draw_idle()

    def save_current_data(self, event):
        if self.current_stats:
            print("\n" + "=" * 40)
            print("【燃料电池装配接触性能报告】")
            print(f"分析区域: {self.current_stats['Coord']}")
            print(f"接触面积占比 (CAR):     {self.current_stats['CAR']:>6.2f} % (影响欧姆电阻)")
            print(f"平均相对压力强度:       {self.current_stats['Mean_Pressure']:>6.2f} (0-255)")
            print(f"压力分布标准差:         {self.current_stats['Std_Pressure']:>6.2f}")
            print(f"压力均匀性变异系数(COV):{self.current_stats['COV']:>6.3f} (指标越低，受压越均匀)")
            print("=" * 40)
            if self.current_stats['COV'] > 0.3:
                print("⚠️ 警告：变异系数较高，可能存在局部应力集中或装配力不均，易导致GDL破裂或漏气。")
        else:
            print("请先在原图中划定有效区域。")


if __name__ == "__main__":
    FuelCellPressureAnalyzer()