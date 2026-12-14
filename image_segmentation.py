import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk


class SimpleEdgeSegmentationGUI:
    # [9 - __init__ : تهيئة النافذة والخصائص الأساسية]
    def __init__(self, root):
        self.root = root
        self.root.title("Image Segmentation Using Advanced Edge Detection")
        self.root.geometry("1220x700")
        self.root.configure(bg="#FFFFFF")

        self.gray = None
        self.photo_refs = {}

        self._style_widgets()
        self._build_controls()
        self._build_layout()

    # [8 - _style_widgets : تنسيق الألوان والخطوط والستايل]
    def _style_widgets(self):
        style = ttk.Style()
        style.configure("White.TFrame", background="#FFFFFF")
        style.configure("White.TLabelframe", background="#FFFFFF")
        style.configure(
            "White.TLabelframe.Label",
            background="#FFFFFF",
            foreground="#0F2942",
            font=("TkDefaultFont", 9, "bold"),
        )
        style.configure("White.TLabel", background="#FFFFFF", foreground="#1E293B")
        style.configure("Ctrl.TLabel", background="#E8F1FA", foreground="#0F2942")
        style.configure("Ctrl.TCheckbutton", background="#E8F1FA", foreground="#0F2942")

        style.configure(
            "Custom.Treeview",
            background="#E8F1FA",
            fieldbackground="#E8F1FA",
            foreground="#0F2942",
            rowheight=24,
            borderwidth=0,
        )
        style.configure(
            "Custom.Treeview.Heading",
            background="#D0E3F5",
            foreground="#0F2942",
            font=("TkDefaultFont", 9, "bold"),
            relief="flat",
        )
        style.map("Custom.Treeview", background=[("selected", "#BDD7EE")])

    # [8 - _build_controls : بناء شريط التحكم والأزرار والحقول بالكامل]
    def _build_controls(self):
        top = tk.LabelFrame(
            self.root, text="Controls", padx=6, pady=5, bg="#E8F1FA", fg="#0F2942"
        )
        top.pack(fill="x", padx=8, pady=(6, 4))

        ttk.Button(top, text="Open Image", command=self.open_image).grid(row=0, column=0, padx=3)
        self.file_lbl = ttk.Label(top, text="No image loaded", width=22, style="Ctrl.TLabel")
        self.file_lbl.grid(row=0, column=1, padx=3)

        self.noise_type = tk.StringVar(value="Gaussian")
        self.noise_level = tk.StringVar(value="20")
        self.denoise_type = tk.StringVar(value="Gaussian")
        self.use_hist_eq = tk.BooleanVar(value=True)

        self.canny_low = tk.StringVar(value="50")
        self.canny_high = tk.StringVar(value="150")
        self.dog_s1 = tk.StringVar(value="1.0")
        self.dog_s2 = tk.StringVar(value="2.5")
        self.dog_thresh = tk.StringVar(value="20")

        ttk.Label(top, text="Noise:", style="Ctrl.TLabel").grid(row=0, column=2, padx=(8, 2))
        ttk.Combobox(
            top, textvariable=self.noise_type,
            values=["None", "Gaussian", "Salt & Pepper"], state="readonly", width=12
        ).grid(row=0, column=3)

        ttk.Label(top, text="Level:", style="Ctrl.TLabel").grid(row=0, column=4, padx=(6, 2))
        ttk.Entry(top, textvariable=self.noise_level, width=5).grid(row=0, column=5)

        ttk.Label(top, text="Denoise:", style="Ctrl.TLabel").grid(row=0, column=6, padx=(6, 2))
        ttk.Combobox(
            top, textvariable=self.denoise_type,
            values=["None", "Gaussian", "Median"], state="readonly", width=9
        ).grid(row=0, column=7)

        ttk.Checkbutton(
            top, text="Hist. Equalization", variable=self.use_hist_eq, style="Ctrl.TCheckbutton"
        ).grid(row=0, column=8, padx=6)
        ttk.Button(top, text="Run", command=self.run_processing).grid(row=0, column=9, padx=5)

        row2 = tk.Frame(top, bg="#E8F1FA")
        row2.grid(row=1, column=0, columnspan=10, sticky="w", pady=(6, 0))

        for idx, (txt, var, w) in enumerate([
            ("Canny Low:", self.canny_low, 5),
            ("Canny High:", self.canny_high, 5),
            ("DoG Sigma1:", self.dog_s1, 5),
            ("DoG Sigma2:", self.dog_s2, 5),
            ("DoG Threshold:", self.dog_thresh, 5),
        ]):
            ttk.Label(row2, text=txt, style="Ctrl.TLabel").grid(
                row=0, column=idx * 2, padx=(8 if idx else 0, 2)
            )
            ttk.Entry(row2, textvariable=var, width=w).grid(row=0, column=idx * 2 + 1)

    # [10 - _build_layout : بناء الكروت الأربعة وجدول المقارنة]
    def _build_layout(self):
        self.img_frame = ttk.Frame(self.root, padding=(6, 2), style="White.TFrame")
        self.img_frame.pack(fill="both", expand=True)

        self.cards = {}
        titles = [
            ("orig", "1. Original"),
            ("prep", "2. Preprocessed"),
            ("canny", "3. Canny Edges"),
            ("dog", "4. DoG Edges"),
        ]
        for col, (key, title) in enumerate(titles):
            box = ttk.LabelFrame(self.img_frame, text=title, padding=4, style="White.TLabelframe")
            box.grid(row=0, column=col, sticky="nsew", padx=4, pady=3)
            img_lbl = ttk.Label(box, anchor="center", style="White.TLabel")
            img_lbl.pack(fill="both", expand=True)
            info_lbl = ttk.Label(box, text="", font=("TkDefaultFont", 8), style="White.TLabel")
            info_lbl.pack(anchor="w", pady=(2, 0))
            self.cards[key] = (img_lbl, info_lbl)
            self.img_frame.columnconfigure(col, weight=1)

        self.img_frame.rowconfigure(0, weight=1)

        table_box = tk.LabelFrame(
            self.root, text="5. Comparison Table", padx=6, pady=5, bg="#E8F1FA", fg="#0F2942"
        )
        table_box.pack(fill="x", padx=8, pady=(2, 8))

        columns = ("method", "params", "edge_pixels", "edge_pct", "note")
        self.table = ttk.Treeview(
            table_box, columns=columns, show="headings", height=2, style="Custom.Treeview"
        )

        headings = {
            "method": "Method",
            "params": "Parameters / Thresholds",
            "edge_pixels": "Edge Pixels",
            "edge_pct": "Edge %",
            "note": "Observation",
        }
        widths = {
            "method": 100,
            "params": 220,
            "edge_pixels": 120,
            "edge_pct": 100,
            "note": 420,
        }
        for col in columns:
            self.table.heading(col, text=headings[col])
            self.table.column(col, width=widths[col], anchor="center" if col != "note" else "w")

        self.table.pack(fill="x")

    # [7 - open_image : فتح الصورة الرمادية من الجهاز]
    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")]
        )
        if not path:
            return
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            messagebox.showerror("Error", "Could not open image.")
            return
        self.gray = img
        self.file_lbl.config(text=Path(path).name)
        self.run_processing()

    # [4 - Noise : دالة إضافة الضوضاء]
    @staticmethod
    def add_noise(gray, n_type, level):
        if n_type == "None" or level <= 0:
            return gray.copy()
        if n_type == "Gaussian":
            noisy = gray.astype(np.float32) + np.random.normal(0, level, gray.shape)
            return np.clip(noisy, 0, 255).astype(np.uint8)
        if n_type == "Salt & Pepper":
            prob = min(level / 100.0, 1.0)
            out = gray.copy()
            rnd = np.random.random(gray.shape)
            out[rnd < prob / 2] = 0
            out[rnd > 1 - prob / 2] = 255
            return out
        return gray.copy()

    # [5 - DeNoise : دالة إزالة الضوضاء]
    @staticmethod
    def remove_noise(img, d_type):
        if d_type == "None":
            return img.copy()
        if d_type == "Gaussian":
            return cv2.GaussianBlur(img, (5, 5), 1.0)
        if d_type == "Median":
            return cv2.medianBlur(img, 5)
        return img.copy()

    # [3 - Hist : دالة تحسين الهيستوجرام مانيوال]
    @staticmethod
    def manual_hist_eq(img):
        hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
        cdf = np.cumsum(hist)
        non_zero = cdf[cdf > 0]
        if non_zero.size == 0 or img.size == non_zero[0]:
            return img.copy()
        cdf_min = non_zero[0]
        cdf_norm = np.round(((cdf - cdf_min) / (img.size - cdf_min)) * 255)
        lut = np.clip(cdf_norm, 0, 255).astype(np.uint8)
        return lut[img]

    # [2 - Canny : دالة كشف الحواف Canny مانيوال]
    @staticmethod
    def manual_canny(img, low, high, sigma=1.0):
        smooth = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)

        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        angle = (np.rad2deg(np.arctan2(gy, gx)) + 180) % 180

        h, w = mag.shape
        nms = np.zeros((h, w), dtype=np.float32)
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                ang = angle[i, j]
                if (0 <= ang < 22.5) or (157.5 <= ang <= 180):
                    n1, n2 = mag[i, j - 1], mag[i, j + 1]
                elif 22.5 <= ang < 67.5:
                    n1, n2 = mag[i - 1, j + 1], mag[i + 1, j - 1]
                elif 67.5 <= ang < 112.5:
                    n1, n2 = mag[i - 1, j], mag[i + 1, j]
                else:
                    n1, n2 = mag[i - 1, j - 1], mag[i + 1, j + 1]

                if mag[i, j] >= n1 and mag[i, j] >= n2:
                    nms[i, j] = mag[i, j]

        strong = 255
        weak = 75
        res = np.zeros((h, w), dtype=np.uint8)
        strong_i, strong_j = np.where(nms >= high)
        weak_i, weak_j = np.where((nms >= low) & (nms < high))

        res[strong_i, strong_j] = strong
        res[weak_i, weak_j] = weak

        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if res[i, j] == weak:
                    if np.any(res[i - 1:i + 2, j - 1:j + 2] == strong):
                        res[i, j] = strong
                    else:
                        res[i, j] = 0

        return res

    # [1 - DoG : دالة كشف الحواف DoG]
    @staticmethod
    def dog_edges(img, s1, s2, thresh):
        if s1 <= 0 or s2 <= 0 or s1 == s2:
            raise ValueError("Sigma values must be positive and different.")
        small, large = sorted((s1, s2))
        g1 = cv2.GaussianBlur(img.astype(np.float32), (0, 0), small)
        g2 = cv2.GaussianBlur(img.astype(np.float32), (0, 0), large)
        diff = np.abs(g1 - g2)
        if diff.max() > 0:
            norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            norm = np.zeros_like(img, dtype=np.uint8)
        _, edges = cv2.threshold(norm, thresh, 255, cv2.THRESH_BINARY)
        return edges

    # [6 - run_processing : دالة التشغيل الرئيسية بالكامل]
    def run_processing(self):
        if self.gray is None:
            messagebox.showwarning("No Image", "Please open an image first.")
            return

        try:
            level = float(self.noise_level.get())
            c_low = int(self.canny_low.get())
            c_high = int(self.canny_high.get())
            s1 = float(self.dog_s1.get())
            s2 = float(self.dog_s2.get())
            d_thresh = int(self.dog_thresh.get())

            if not (0 <= c_low < c_high <= 255):
                raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255.")
            if not (0 <= d_thresh <= 255):
                raise ValueError("DoG threshold must be between 0 and 255.")
        except ValueError as err:
            messagebox.showerror("Input Error", str(err))
            return

        noisy = self.add_noise(self.gray, self.noise_type.get(), level)
        denoised = self.remove_noise(noisy, self.denoise_type.get())
        prep = self.manual_hist_eq(denoised) if self.use_hist_eq.get() else denoised

        canny = self.manual_canny(prep, c_low, c_high)
        dog = self.dog_edges(prep, s1, s2, d_thresh)

        total = prep.size
        c_px = int(np.count_nonzero(canny))
        d_px = int(np.count_nonzero(dog))
        c_pct = (c_px / total) * 100
        d_pct = (d_px / total) * 100

        h, w = self.gray.shape
        self._set_panel("orig", self.gray, f"Size: {w}x{h}")
        self._set_panel(
            "prep", prep,
            f"Noise={self.noise_type.get()} | Denoise={self.denoise_type.get()} | HistEq={self.use_hist_eq.get()}"
        )
        self._set_panel("canny", canny, f"Low={c_low}, High={c_high} | {c_px} px ({c_pct:.2f}%)")
        self._set_panel("dog", dog, f"s1={s1}, s2={s2}, T={d_thresh} | {d_px} px ({d_pct:.2f}%)")

        # [10 - جدول المقارنة : تحديث صفوف الجدول والملاحظات]
        for row in self.table.get_children():
            self.table.delete(row)

        canny_note = "Fewer false edges (cleaner)" if c_px < d_px else "More edge pixels detected"
        dog_note = "More edge pixels / thicker response" if d_px > c_px else "Fewer edge pixels detected"

        self.table.insert("", "end", values=(
            "Canny",
            f"Low={c_low}, High={c_high}",
            c_px,
            f"{c_pct:.2f}%",
            canny_note,
        ))
        self.table.insert("", "end", values=(
            "DoG",
            f"s1={s1}, s2={s2}, Thresh={d_thresh}",
            d_px,
            f"{d_pct:.2f}%",
            dog_note,
        ))

    # [7 - _set_panel : تحويل وعرض الصور داخل الكروت]
    def _set_panel(self, key, array, info_text):
        img_lbl, info_lbl = self.cards[key]
        pil_img = Image.fromarray(array)
        pil_img.thumbnail((275, 250), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_img)
        self.photo_refs[key] = photo
        img_lbl.config(image=photo)
        info_lbl.config(text=info_text)


# [9 - __main__ : نقطة بدء تشغيل البرنامج]
if __name__ == "__main__":
    root = tk.Tk()
    SimpleEdgeSegmentationGUI(root)
    root.mainloop()