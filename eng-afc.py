import cv2
import numpy as np
import matplotlib

# Force the interactive backend BEFORE importing pyplot
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector, Button
import tkinter as tk
from tkinter import filedialog
import os
import ctypes
import datetime

# --- Scientific Plotting Configuration ---
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "savefig.dpi": 600,
    "axes.unicode_minus": False
})


class ScientificPEMFCAnalyzer:
    def __init__(self):
        # 1. Initialize Tkinter and bring dialog to front
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.attributes("-topmost", True)

        self.file_path = filedialog.askopenfilename(
            title="Select Pressure Film Image",
            filetypes=[("Image files", "*.jpg *.png *.tif *.bmp")]
        )

        # Cleanup Tkinter root after selection
        self.root.destroy()

        if not self.file_path:
            print("Selection cancelled.")
            return

        print(f"Loading: {os.path.basename(self.file_path)}")
        self.raw_img = cv2.imdecode(np.fromfile(self.file_path, dtype=np.uint8), cv2.IMREAD_COLOR)

        if self.raw_img is None:
            print("Error: Image could not be loaded.")
            return

        self.green_channel = self.raw_img[:, :, 1]
        self.raw_rgb = cv2.cvtColor(self.raw_img, cv2.COLOR_BGR2RGB)
        self.stats = None

        self.setup_ui()

    def setup_ui(self):
        # Create figure and subplots
        self.fig, self.axs = plt.subplots(2, 2, figsize=(12, 8))
        self.fig.canvas.manager.set_window_title('PEMFC Scientific Analysis Station')

        self.ax_orig = self.axs[0, 0]
        self.ax_heat = self.axs[0, 1]
        self.ax_hist = self.axs[1, 0]
        self.ax_prof = self.axs[1, 1]

        plt.subplots_adjust(bottom=0.15, hspace=0.3, wspace=0.25)

        # Plot original ROI
        self.ax_orig.imshow(self.raw_rgb)
        self.ax_orig.set_title("1. ROI Selection (Drag Mouse)")

        # Initialize placeholders
        for ax, title in zip([self.ax_heat, self.ax_hist, self.ax_prof],
                             ["2. Pressure Heatmap", "3. Intensity Distribution", "4. Spatial Profile"]):
            ax.set_title(title)
            if ax != self.ax_hist: ax.axis('off')

        # Selector
        self.RS = RectangleSelector(
            self.ax_orig, self.onselect, useblit=True, button=[1],
            minspanx=10, minspany=10, interactive=True,
            props=dict(facecolor='red', edgecolor='white', alpha=0.3, fill=True)
        )

        # Button
        ax_btn = plt.axes([0.4, 0.03, 0.2, 0.05])
        self.btn = Button(ax_btn, 'Export Journal Report', color='#f0f0f0', hovercolor='#cce5ff')
        self.btn.on_clicked(self.save_data)

        print("Interface ready. Please select the ROI in the plot window.")
        plt.show()

    def onselect(self, eclick, erelease):
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        x1, x2 = sorted([max(0, x1), min(self.green_channel.shape[1], x2)])
        y1, y2 = sorted([max(0, y1), min(self.green_channel.shape[0], y2)])

        roi = self.green_channel[y1:y2, x1:x2]
        if roi.size < 100: return

        # Calculation Logic
        roi_filtered = cv2.medianBlur(roi, 5)
        pressure_map = 255 - roi_filtered
        _, mask = cv2.threshold(roi_filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        active = pressure_map[mask == 255]

        if active.size == 0: return

        car = (np.count_nonzero(mask) / mask.size) * 100
        p_mean, p_std, p_max = np.mean(active), np.std(active), np.max(active)
        cov = p_std / p_mean if p_mean > 0 else 0

        # Update Views
        self.ax_heat.clear()
        self.ax_heat.axis('off')
        heat = cv2.bitwise_and(pressure_map, pressure_map, mask=mask)
        im = self.ax_heat.imshow(heat, cmap='magma', vmin=0, vmax=255)
        self.ax_heat.set_title(f"2. Heatmap | CAR: {car:.1f}% | COV: {cov:.3f}")

        if not hasattr(self, 'cbar'):
            self.cbar = self.fig.colorbar(im, ax=self.ax_heat, fraction=0.046, pad=0.04)
        else:
            self.cbar.update_normal(im)

        self.ax_hist.clear()
        self.ax_hist.hist(active, bins=40, color='#1f77b4', alpha=0.7, density=True, edgecolor='black', lw=0.5)
        self.ax_hist.axvline(p_mean, color='red', ls='--', label=f'Mean: {p_mean:.1f}')
        self.ax_hist.set_title("3. Intensity Distribution")
        self.ax_hist.set_xlabel("Relative Pressure (a.u.)")
        self.ax_hist.legend(frameon=False)

        self.ax_prof.clear()
        self.ax_prof.axis('on')
        profile = np.mean(heat, axis=0)
        self.ax_prof.plot(profile, color='#d62728', lw=1)
        self.ax_prof.set_title("4. Spatial Profile")
        self.ax_prof.set_xlabel("Width (px)")
        self.ax_prof.grid(True, ls=':', alpha=0.5)

        self.stats = {"CAR": car, "Mean": p_mean, "Max": p_max, "COV": cov, "BBox": (y1, y2, x1, x2)}
        self.fig.canvas.draw_idle()

    def save_data(self, event):
        if not self.stats: return
        path = os.path.dirname(self.file_path)
        base = os.path.splitext(os.path.basename(self.file_path))[0]
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")

        self.fig.savefig(os.path.join(path, f"{base}_Scientific_Report_{ts}.png"), dpi=600, bbox_inches='tight')

        with open(os.path.join(path, f"{base}_Data_{ts}.csv"), 'w') as f:
            f.write("Parameter,Value\n")
            for k, v in self.stats.items(): f.write(f"{k},{v}\n")
        print(f"Exported to: {path}")


if __name__ == "__main__":
    ScientificPEMFCAnalyzer()