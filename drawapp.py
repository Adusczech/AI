import traceback
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np


class DrawApp:
    def __init__(self, model):
        self.model = model

        self.root = tk.Tk()
        self.root.title("Nakresli číslici")

        self.canvas = tk.Canvas(self.root, width=280, height=280, bg='white')
        self.canvas.pack()

        self.button_predict = tk.Button(self.root, text="Předpovědět", command=self.predict)
        self.button_predict.pack(pady=2)

        self.button_clear = tk.Button(self.root, text="Smazat", command=self.clear)
        self.button_clear.pack(pady=2)

        self.result = tk.Label(self.root, text="Nakresli číslici a klikni na Předpovědět",
                               justify="left", font=("Arial", 12), wraplength=300)
        self.result.pack(pady=6)

        self.canvas.bind('<B1-Motion>', self.paint)

        self.image = Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.image)

        self.root.mainloop()

    def paint(self, event):
        x1, y1 = event.x - 12, event.y - 12
        x2, y2 = event.x + 12, event.y + 12
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', outline='black')
        self.draw.ellipse([x1, y1, x2, y2], fill=0)

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill=255)
        self.result.config(text="Nakresli číslici a klikni na Předpovědět")

    def predict(self):
        print(">>> Kliknuto na Předpovědět", flush=True)
        self.result.config(text="Počítám...")
        self.root.update_idletasks()
        try:
            img = ImageOps.invert(self.image)

            bbox = img.getbbox()
            if bbox is None:
                self.result.config(text="Nejdřív nakresli číslici.")
                return
            img = img.crop(bbox)

            w, h = img.size
            scale = 20.0 / max(w, h)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img = img.resize((new_w, new_h), Image.LANCZOS)

            canvas28 = Image.new("L", (28, 28), 0)
            canvas28.paste(img, ((28 - new_w) // 2, (28 - new_h) // 2))

            arr = np.array(canvas28).astype("float32")
            total = arr.sum()
            ys, xs = np.indices(arr.shape)
            cy = (ys * arr).sum() / total
            cx = (xs * arr).sum() / total
            arr = np.roll(arr, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))

            arr = arr / 255.0
            x = arr.reshape(1, 28, 28, 1)

            prediction = self.model(x, training=False).numpy()[0]
            top3 = np.argsort(prediction)[::-1][:3]
            number = int(top3[0])
            confidence = float(prediction[number]) * 100

            text = f"Předpovězená číslice: {number}\nJistota modelu: {confidence:.1f} %\n\nTop 3:"
            for i in top3:
                text += f"\n  {int(i)}: {float(prediction[i]) * 100:.1f} %"

            print(text, flush=True)
            self.result.config(text=text)
        except Exception:
            err = traceback.format_exc()
            print(err, flush=True)
            self.result.config(text="Chyba:\n" + err[-400:])
