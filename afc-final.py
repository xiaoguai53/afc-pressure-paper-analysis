import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Button
import tkinter as tk
from tkinter import filedialog
import os
import ctypes
import datetime

# 解决 Windows 高分屏模糊与中文显示问题
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class ScientificFuelCellAnalyzer:
    def __init__(self):
        root = tk.Tk()
        root.withdraw()
        self.file_path = filedialog.askopenfilename(
            title="选择压敏纸照片 (用于全参数分析)",
            filetypes=[("Image files", "*.jpg *.png *.tif *.bmp")]
        )
        if not self.file_path: return

        print(f"载入图像: {os.path.basename(self.file_path)}")
        self.raw_img = cv2.imdecode(np.fromfile(self.file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if self.raw_img is None:
            print("读取失败，请检查文件。")
            return

        # 科研级处理起点：提取绿通道
        self.green_channel = self.raw_img[:, :, 1]
        self.raw_rgb = cv2.cvtColor(self.raw_img, cv2.COLOR_BGR2RGB)

        self.setup_ui()

    def setup_ui(self):
        """初始化 2x2 科学分析面板"""
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.canvas.manager.set_window_title('科研级燃料电池压力分布全参数分析系统')

        self.ax_orig = plt.subplot(2, 2, 1)
        self.ax_heat = plt.subplot(2, 2, 2)
        self.ax_hist = plt.subplot(2, 2, 3)
        self.ax_prof = plt.subplot(2, 2, 4)
        plt.subplots_adjust(bottom=0.15, hspace=0.35, wspace=0.2)

        self.ax_orig.imshow(self.raw_rgb)
        self.ax_orig.set_title("1. ROI 选取 (框选反应区)")

        for ax, title in zip([self.ax_heat, self.ax_hist, self.ax_prof],
                             ["2. 相对压力场热力图", "3. 有效接触区压力强度分布", "4. 垂直向空间压力剖面"]):
            ax.text(0.5, 0.5, "等待框选 ROI...", ha='center', va='center', color='gray')
            ax.set_title(title)
            if ax == self.ax_heat: ax.axis('off')

        self.RS = RectangleSelector(
            self.ax_orig, self.onselect, useblit=True, button=[1],
            minspanx=20, minspany=20, interactive=True,
            props=dict(facecolor='red', edgecolor='white', alpha=0.3, fill=True)
        )

        ax_btn = plt.axes([0.45, 0.03, 0.15, 0.05])
        self.btn = Button(ax_btn, '保存全参数分析报告', color='#e0e0e0', hovercolor='#a0c8f0')
        self.btn.on_clicked(self.save_data)

        self.stats = None
        plt.show()

    def onselect(self, eclick, erelease):
        """执行核心图像算法与全参数计算"""
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        x1, x2 = sorted([max(0, x1), min(self.green_channel.shape[1], x2)])
        y1, y2 = sorted([max(0, y1), min(self.green_channel.shape[0], y2)])

        roi = self.green_channel[y1:y2, x1:x2]
        if roi.size < 400: return

        # 算法流程 2-4
        roi_filtered = cv2.medianBlur(roi, 5)
        pressure_map = 255 - roi_filtered
        _, contact_mask = cv2.threshold(roi_filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        active_pixels = pressure_map[contact_mask == 255]
        if len(active_pixels) == 0: return

        # 算法流程 5：全参数计算
        car = (np.count_nonzero(contact_mask) / contact_mask.size) * 100
        p_mean = np.mean(active_pixels)
        p_std = np.std(active_pixels)
        p_max = np.max(active_pixels)
        p_min = np.min(active_pixels)
        cov = p_std / p_mean if p_mean > 0 else 0

        # --- 视图更新 ---
        # 2. 热力图
        self.ax_heat.clear()
        heat_disp = cv2.bitwise_and(pressure_map, pressure_map, mask=contact_mask)
        im = self.ax_heat.imshow(heat_disp, cmap='jet', vmin=0, vmax=255)
        self.ax_heat.set_title(f"2. 压力热场 | CAR: {car:.1f}% | COV: {cov:.3f}")
        self.ax_heat.axis('off')
        if not hasattr(self, 'cbar'):
            self.cbar = self.fig.colorbar(im, ax=self.ax_heat, fraction=0.046, pad=0.04, label="压力强度 (0-255)")
        else:
            self.cbar.update_normal(im)

        # 3. 直方图
        self.ax_hist.clear()
        self.ax_hist.hist(active_pixels, bins=60, color='teal', alpha=0.7, edgecolor='black', linewidth=0.5)
        self.ax_hist.axvline(p_mean, color='red', ls='--', lw=2, label=f'Mean: {p_mean:.1f}')
        self.ax_hist.axvline(p_max, color='orange', ls=':', lw=1.5, label=f'Max: {p_max}')
        self.ax_hist.set_title("3. 压力强度概率密度分布")
        self.ax_hist.legend()

        # 4. 空间剖面
        self.ax_prof.clear()
        col_means = np.sum(heat_disp, axis=0) / (np.sum(contact_mask == 255, axis=0) + 1e-5)
        self.ax_prof.plot(col_means, color='indigo', lw=1.5)
        self.ax_prof.set_title("4. 垂直向空间压力剖面 (宏观形变诊断)")
        self.ax_prof.set_xlabel("X 轴向跨度 (Pixels)")
        self.ax_prof.set_ylabel("相对平均压力")
        self.ax_prof.grid(ls='--', alpha=0.5)

        # 缓存全量数据
        self.stats = {
            "Time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "CAR": car, "Mean": p_mean, "Std": p_std,
            "Max": p_max, "Min": p_min, "COV": cov,
            "Coord": (x1, y1, x2, y2)
        }
        self.fig.canvas.draw_idle()

    def save_data(self, event):
        if not self.stats: return
        base_dir = os.path.dirname(self.file_path)
        name = os.path.splitext(os.path.basename(self.file_path))[0]
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # 导出高清矢量图替代品
        self.fig.savefig(os.path.join(base_dir, f"{name}_Analysis_{ts}.png"), dpi=300, bbox_inches='tight')

        # 导出科研级 CSV 格式数据报告
        csv_path = os.path.join(base_dir, f"{name}_Params_{ts}.csv")
        with open(csv_path, 'w', encoding='utf-8-sig') as f:
            f.write("Parameter,Value,Unit,Description\n")
            f.write(f"Timestamp,{self.stats['Time']},-,Analysis execution time\n")
            f.write(f"ROI_Coordinates,\"{self.stats['Coord']}\",pixels,Selected region bounding box\n")
            f.write(f"CAR (Contact Area Ratio),{self.stats['CAR']:.4f},%,Percentage of active contact area\n")
            f.write(f"Mean Pressure,{self.stats['Mean']:.4f},a.u.,Average relative pressure intensity\n")
            f.write(f"Max Pressure,{self.stats['Max']:.4f},a.u.,Peak pressure (risk of GDL fracture)\n")
            f.write(f"Min Active Pressure,{self.stats['Min']:.4f},a.u.,Minimum pressure in contact zone\n")
            f.write(f"Pressure Std Dev,{self.stats['Std']:.4f},a.u.,Standard deviation of pressure field\n")
            f.write(f"COV (Coeff of Variation),{self.stats['COV']:.4f},-,Index of global pressure uniformity\n")

        print(f"\n[科研数据已保存] 路径: {base_dir}")
        print(f"-> 图像: {name}_Analysis_{ts}.png (300 DPI)")
        print(f"-> 数据: {name}_Params_{ts}.csv")


if __name__ == "__main__":
    ScientificFuelCellAnalyzer()