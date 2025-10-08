# app.py
import os
import numpy as np
import cv2
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageTk
import tensorflow as tf

MODEL_PATH = "mnist_cnn_model.keras"
CANVAS_SIZE = 280
IMG_SIZE = 28

# Load model (must be trained first)
if not os.path.exists(MODEL_PATH):
    messagebox.showerror("Error", "Model not found! Please run train_model.py first.")
    raise SystemExit

model = tf.keras.models.load_model(MODEL_PATH)

class MNISTDrawApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer")
        self.root.configure(bg="#111")
        self.root.geometry("380x520")

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black", cursor="cross")
        self.canvas.pack(pady=12)

        self.tk_image = ImageTk.PhotoImage(self.image.resize((CANVAS_SIZE, CANVAS_SIZE)))
        self.canvas_img_obj = self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)

        # Control panel
        ctrl = tk.Frame(root, bg="#111")
        ctrl.pack(pady=6)

        self.brush_size = tk.IntVar(value=12)
        tk.Label(ctrl, text="Brush", bg="#111", fg="white").grid(row=0, column=0, padx=4)
        tk.Spinbox(ctrl, from_=2, to=30, textvariable=self.brush_size, width=5).grid(row=0, column=1, padx=4)

        self.dilate_iter = tk.IntVar(value=1)
        tk.Label(ctrl, text="Dilation", bg="#111", fg="white").grid(row=0, column=2, padx=4)
        tk.Spinbox(ctrl, from_=0, to=3, textvariable=self.dilate_iter, width=4).grid(row=0, column=3, padx=4)

        tk.Button(ctrl, text="Predict", command=self.on_predict, width=10).grid(row=0, column=4, padx=6)
        tk.Button(ctrl, text="Show processed", command=self.show_processed, width=12).grid(row=0, column=5, padx=6)
        tk.Button(ctrl, text="Clear", command=self.clear_all, width=8).grid(row=0, column=6, padx=6)

        self.result_label = tk.Label(root, text="Draw a digit (0–9) and press Predict", font=("Arial", 14), bg="#111", fg="white")
        self.result_label.pack(pady=8)

        self.last_x = None
        self.last_y = None

        self.canvas.bind("<B1-Motion>", self.draw_event)
        self.canvas.bind("<ButtonPress-1>", self.start_pos)
        self.canvas.bind("<ButtonRelease-1>", self.reset_pos)

    def start_pos(self, event):
        self.last_x, self.last_y = event.x, event.y
        self._draw_circle(event.x, event.y)

    def reset_pos(self, event):
        self.last_x, self.last_y = None, None

    def draw_event(self, event):
        x, y = event.x, event.y
        r = int(self.brush_size.get())
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(self.last_x, self.last_y, x, y, fill="white", width=r*2, capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, x, y], fill=255, width=r*2)
        else:
            self._draw_circle(x, y)
        self.last_x, self.last_y = x, y
        self._update_canvas_image()

    def _draw_circle(self, x, y):
        r = int(self.brush_size.get())
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255, outline=255)
        self._update_canvas_image()

    def _update_canvas_image(self):
        self.tk_image = ImageTk.PhotoImage(self.image.resize((CANVAS_SIZE, CANVAS_SIZE)))
        self.canvas.itemconfig(self.canvas_img_obj, image=self.tk_image)
        self.canvas.image = self.tk_image

    def clear_all(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.tk_image = ImageTk.PhotoImage(self.image.resize((CANVAS_SIZE, CANVAS_SIZE)))
        self.canvas_img_obj = self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)
        self.canvas.image = self.tk_image
        self.result_label.config(text="Draw a digit (0–9) and press Predict")

    def preprocess_for_model(self):
        arr = np.array(self.image)
        if arr.max() == 0:
            return None
        _, th = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        digit = th[y:y+h, x:x+w]
        if int(self.dilate_iter.get()) > 0:
            kernel = np.ones((2, 2), np.uint8)
            digit = cv2.dilate(digit, kernel, iterations=int(self.dilate_iter.get()))
        h_d, w_d = digit.shape
        if h_d > w_d:
            new_h, new_w = 20, int((w_d * 20) / h_d)
        else:
            new_w, new_h = 20, int((h_d * 20) / w_d)
        resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)
        top = (20 - new_h) // 2
        bottom = 20 - new_h - top
        left = (20 - new_w) // 2
        right = 20 - new_w - left
        padded20 = np.pad(resized, ((top, bottom), (left, right)), 'constant', constant_values=0)
        padded28 = np.pad(padded20, ((4, 4), (4, 4)), 'constant', constant_values=0)
        final = padded28.astype('float32') / 255.0
        return final.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    def on_predict(self):
        data = self.preprocess_for_model()
        if data is None:
            messagebox.showinfo("No drawing", "Please draw a digit before predicting.")
            return
        preds = model.predict(data)
        digit = int(np.argmax(preds))
        conf = float(np.max(preds))
        self.result_label.config(text=f"Predicted: {digit} — {conf*100:.1f}% confidence")

    def show_processed(self):
        data = self.preprocess_for_model()
        if data is None:
            messagebox.showinfo("No drawing", "Please draw a digit first.")
            return
        img = (data[0].squeeze() * 255).astype(np.uint8)
        preview = cv2.resize(img, (CANVAS_SIZE, CANVAS_SIZE), interpolation=cv2.INTER_NEAREST)
        preview_pil = Image.fromarray(preview)
        win = tk.Toplevel(self.root)
        win.title("Processed Image")
        tk_img = ImageTk.PhotoImage(preview_pil)
        lbl = tk.Label(win, image=tk_img)
        lbl.image = tk_img
        lbl.pack(padx=8, pady=8)

if __name__ == "__main__":
    root = tk.Tk()
    app = MNISTDrawApp(root)
    root.mainloop()
