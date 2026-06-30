import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Slider, Button
import tkinter as tk
from tkinter import filedialog
import os

# 高清支持与字体适配
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class PEMFC_PeakMap_Analyzer:
    def __init__(self):
        root = tk.Tk();
        root.withdraw()
        self.file_path = filedialog.askopenfilename(title="选择压敏纸照片 (显色较淡适用)")
        if not self.file_path: return

        print("正在载入并进行增强处理...")
        self.raw_bgr = cv2.imread(self.file_path)

        # 预处理：提取绿色通道，并应用 CLAHE 增强微观纹理
        self.green = self.raw_bgr[:, :, 1]
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
        self.enhanced = clahe.apply(self.green)

        # 设置交互布局
        self.fig = plt.figure(figsize=(18, 9))
        self.ax_orig = plt.subplot(1, 2, 1)  # 原图
        self.ax_res = plt.subplot(1, 2, 2)  # 伪彩色云图
        plt.subplots_adjust(bottom=0.25)

        self.ax_orig.imshow(cv2.cvtColor(self.raw_bgr, cv2.COLOR_BGR2RGB))
        self.ax_orig.set_title("1. 原始照片 (鼠标拖拽选择区域)")

        # 初始滑块：调节云图对浅色压痕的敏感度
        ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
        self.slider = Slider(ax_slider, '云图敏感度', 0.5, 5.0, valinit=2.0)
        self.slider.on_changed(self.update_analysis)

        # 添加数据对比按钮
        ax_btn = plt.axes([0.8, 0.05, 0.1, 0.05])
        self.btn = Button(ax_btn, '分析选区数据')
        self.btn.on_clicked(self.calculate_data)

        self.RS = RectangleSelector(self.ax_orig, self.on_select, interactive=True)

        self.roi_heatmap = None  # 暂存当前的 ROI 云图
        self.stats_text = None  # 用于清除数据文本
        print("系统已就绪！请在左图框选不同流场区域。")
        plt.show()

    def on_select(self, eclick, erelease):
        """当用户选择 ROI 后触发"""
        self.update_analysis(None)

    def update_analysis(self, val):
        """核心：生成伪彩色相对压力云图（峰值图）"""
        # 获取当前的选区坐标
        if not self.RS.active: return
        extents = self.RS.extents  # [xmin, xmax, ymin, ymax]
        x1, y1 = int(extents[0]), int(extents[2])
        x2, y2 = int(extents[1]), int(extents[3])

        roi = self.enhanced[y1:y2, x1:x2]
        if roi.size < 100: return

        # === 【第 14 轮迭代核心修正】 ===
        # A. 图像归一化 (Normalization)：不管印子多浅，强行拉伸灰度范围到 [0, 255]
        # 注意：CLAHE 已在前面应用，这里做 min-max 拉伸
        norm_roi = cv2.normalize(roi, None, 255, 0, cv2.NORM_MINMAX)

        # B. 像素反转：红色浅（灰度大）-> 变为小值（蓝色区）；红色深（灰度小）-> 变为大值（红色区）
        inverted_roi = 255 - norm_roi

        # C. 调节敏感度：利用乘法拉大中等压力的灰度差异
        alpha = self.slider.val
        adjusted_roi = np.clip(inverted_roi * alpha, 0, 255).astype(np.uint8)

        # D. 应用伪彩色映射 (COLORMAP_JET)：生成红黄蓝云图 (这就是峰值图)
        self.roi_heatmap = cv2.applyColorMap(adjusted_roi, cv2.COLORMAP_JET)

        # 更新可视化
        self.ax_res.clear()
        self.ax_res.imshow(self.roi_heatmap)
        self.ax_res.set_title(f"2. 相对压力云图 (暖色=峰值区, 敏感度={alpha:.1f})")
        self.ax_res.axis('off')

        if self.stats_text: self.stats_text.remove(); self.stats_text = None
        self.fig.canvas.draw_idle()

    def calculate_data(self, event):
        """点击按钮后，从云图中分析深度数据并在控制台打印"""
        if self.roi_heatmap is None: return

        # 1. 将云图转回灰度进行统计 (0-255，越大压力越大)
        hsv_roi = cv2.cvtColor(self.roi_heatmap, cv2.COLOR_BGR2HSV)
        v_channel = hsv_roi[:, :, 2]  # 亮度通道代表拉伸后的相对压力

        # 2. 统计高压力像素占比 (相对 CAR)
        # 这里设定一个较低的阈值（例如 50），统计高于此处的像素占比
        rel_car_mask = v_channel > 50
        rel_car = (np.count_nonzero(rel_car_mask) / v_channel.size) * 100

        # 3. 统计压力分布一致性 (用灰度标准差 SD)
        # 标准差越小，不同接触点之间压力越均匀。金属泡沫应显著小于沟槽。
        pressure_std = np.std(v_channel)

        print("\n" + "=" * 40)
        print(f"【相对压力云图分析报告】")
        print(f"相对高压区像素占比 (Rel_CAR): {rel_car:.2f}%")
        print(f"压力分布均匀性 (SD, 越小越匀): {pressure_std:.2f}")
        print("-" * 40)
        print("结论深挖建议：")
        print(" - 对比沟槽 vs 泡沫，观察泡沫的 SD 是否显著降低，证明其压力补偿能力。")
        print(" - 观察云图中暖色块（红色/黄色）的分布。泡沫应显示为细碎且均匀的点阵暖色。")
        print("=" * 40)


if __name__ == "__main__":
    PEMFC_PeakMap_Analyzer()