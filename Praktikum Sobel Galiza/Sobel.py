import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from tkinter import Tk, Frame
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Sobel X
sobelX = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

# Sobel Y
sobelY = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

# Load Image
image = imageio.imread(r'C:\Users\galiz\Downloads\Fotoku.jpg')

# Convert to grayscale
if image.ndim == 3:
    image = image.mean(axis=2)

# Padding
imgPad = np.pad(image, pad_width=1, mode='constant', constant_values=0)

Gx = np.zeros_like(imgPad, dtype=float)
Gy = np.zeros_like(imgPad, dtype=float)

# Convolution
for y in range(1, imgPad.shape[0] - 1):
    for x in range(1, imgPad.shape[1] - 1):
        area = imgPad[y-1:y+2, x-1:x+2]
        Gx[y, x] = np.sum(area * sobelX)
        Gy[y, x] = np.sum(area * sobelY)

# Gradient magnitude
G = np.sqrt(Gx**2 + Gy**2)
G = (G / G.max()) * 255
G = G.astype(np.uint8)

# Build GUI
root = Tk()
root.title("Sobel Edge Detection - GUI Output")
root.geometry("900x900")

frame = Frame(root)
frame.pack(fill="both", expand=True)

fig, axs = plt.subplots(2, 2, figsize=(8, 8))

axs[0, 0].imshow(image, cmap='gray')
axs[0, 0].set_title("Original")
axs[0, 0].axis('off')

axs[0, 1].imshow(Gx, cmap='gray')
axs[0, 1].set_title("Gx")
axs[0, 1].axis('off')

axs[1, 0].imshow(Gy, cmap='gray')
axs[1, 0].set_title("Gy")
axs[1, 0].axis('off')

axs[1, 1].imshow(G, cmap='gray')
axs[1, 1].set_title("Edges")
axs[1, 1].axis('off')

plt.tight_layout()

canvas = FigureCanvasTkAgg(fig, master=frame)
canvas.draw()
canvas.get_tk_widget().pack(fill="both", expand=True)

root.mainloop()