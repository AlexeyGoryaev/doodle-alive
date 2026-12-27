"""Draw a vehicle and a neural network guesses which one, while you draw.

Data: Google "Quick, Draw!" doodles (CC BY 4.0)
      https://github.com/googlecreativelab/quickdraw-dataset
The first run downloads about 21 MB, trains for a few minutes and saves the model.
Needs: pip install numpy scikit-learn joblib
"""
import io
import os
import threading
import tkinter as tk
import urllib.parse
import urllib.request

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

VEHICLES = ["airplane", "bicycle", "bus", "car", "helicopter",
            "motorbike", "sailboat", "train", "truck"]
PER_CLASS = 3000
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicle_doodle.joblib")
SIZE, BRUSH = 280, 8

def download(name):
    """Fetch only the first PER_CLASS drawings of one very large file."""
    wanted = 1024 + PER_CLASS * 784
    request = urllib.request.Request(URL.format(urllib.parse.quote(name)),
                                     headers={"Range": f"bytes=0-{wanted - 1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        stream = io.BytesIO(response.read(wanted))
    np.lib.format.read_magic(stream)
    np.lib.format.read_array_header_1_0(stream)   # skip the file header
    pixels = np.frombuffer(stream.read(PER_CLASS * 784), dtype=np.uint8)
    return pixels.reshape(-1, 28, 28) / 255.0

def normalise(image):
    """Crop to the drawing and centre it in 28x28, the same way for all images."""
    rows, cols = np.nonzero(image > 0.1)
    if len(rows) == 0:
        return np.zeros(784)
    crop = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = crop.shape
    scale = 240 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    big = crop[(np.arange(nh) * h // nh)[:, None], np.arange(nw) * w // nw]
    square = np.zeros((280, 280))
    top, left = (280 - nh) // 2, (280 - nw) // 2
    square[top:top + nh, left:left + nw] = big
    return square.reshape(28, 10, 28, 10).mean(axis=(1, 3)).ravel()

def train():
    X, y = [], []
    for name in VEHICLES:
        print("Downloading", name, "...", flush=True)
        for image in download(name):
            X.append(normalise(image))
            y.append(name)
    X, y = np.array(X, dtype=np.float32), np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print("Training (a few minutes)...")
    model = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, batch_size=128,
                          max_iter=25, early_stopping=True, random_state=42, verbose=True)
    model.fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test)))
    joblib.dump(model, MODEL_FILE)
    return model

class Game:
    def __init__(self, root, model):
        self.model = model
        root.title("What vehicle is it?")
        tk.Label(root, text="Draw one of: " + ", ".join(VEHICLES), wraplength=SIZE).pack(pady=6)
        self.pad = tk.Canvas(root, width=SIZE, height=SIZE, bg="black", cursor="pencil")
        self.pad.pack(padx=8)
        self.message = tk.Label(root, font=("Segoe UI", 15, "bold"), height=3)
        self.message.pack()
        tk.Button(root, text="Clear (C)", command=self.clear).pack(pady=6)
        self.ink = np.zeros((SIZE, SIZE))
        self.last, self.moves = None, 0
        self.pad.bind("<Button-1>", self.draw)
        self.pad.bind("<B1-Motion>", self.draw)
        self.pad.bind("<ButtonRelease-1>", self.release)
        root.bind("c", self.clear)

    def draw(self, event):
        start = self.last or (event.x, event.y)
        steps = int(max(abs(event.x - start[0]), abs(event.y - start[1])) // 3) + 1
        yy, xx = np.ogrid[:SIZE, :SIZE]
        for t in np.linspace(0, 1, steps + 1):
            x = int(start[0] + t * (event.x - start[0]))
            y = int(start[1] + t * (event.y - start[1]))
            self.pad.create_oval(x - BRUSH, y - BRUSH, x + BRUSH, y + BRUSH, fill="white", outline="white")
            self.ink[(xx - x) ** 2 + (yy - y) ** 2 <= BRUSH ** 2] = 1
        self.last = (event.x, event.y)
        self.moves += 1
        if self.moves % 10 == 0:   # guess while you are still drawing
            self.guess()

    def release(self, event=None):
        self.last = None
        self.guess()

    def guess(self):
        chances = self.model.predict_proba([normalise(self.ink)])[0]
        order = np.argsort(chances)[::-1][:3]
        self.message.config(text="\n".join(
            f"{self.model.classes_[i]}: {chances[i]:.0%}" for i in order))

    def clear(self, event=None):
        self.pad.delete("all")
        self.ink[:] = 0
        self.message.config(text="")

def main():
    """Open a window at once; prepare the model in the background."""
    root = tk.Tk()
    root.title("What vehicle is it?")
    status = tk.Label(root, padx=30, pady=30, font=("Segoe UI", 12),
                      text="Getting ready...\nThe first start takes a few minutes.")
    status.pack()
    result = {}

    def prepare():
        try:
            result["model"] = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else train()
        except Exception as error:
            result["error"] = error

    worker = threading.Thread(target=prepare, daemon=True)
    worker.start()

    def check():
        if worker.is_alive():
            root.after(300, check)
        elif "error" in result:
            status.config(text=f"Could not start:\n{result['error']}", wraplength=350)
        else:
            status.destroy()
            Game(root, result["model"])

    root.after(300, check)
    root.mainloop()

if __name__ == "__main__":
    main()
