import cv2
import numpy as np
import matplotlib.pyplot as plt

#读取图像
img = cv2.imread('ex1/hfut.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#卷积函数
def my_convolve(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    result = np.zeros_like(image, dtype=np.float32)
    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            result[i, j] = np.sum(region * kernel)
    return result

#定义卷积核与Sobel算子
kernel = np.array([[1, 0, -1],
                   [2, 0, -2],
                   [1, 0, -1]], dtype=np.float32)

sobel_x_kernel = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float32)

sobel_y_kernel = np.array([[-1, -2, -1],
                           [0, 0, 0],
                           [1, 2, 1]], dtype=np.float32)

#卷积滤波
filtered = my_convolve(img_gray, kernel)
sobel_x = my_convolve(img_gray, sobel_x_kernel)
sobel_y = my_convolve(img_gray, sobel_y_kernel)
sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

#计算颜色直方图
hist_r = np.zeros(256)
hist_g = np.zeros(256)
hist_b = np.zeros(256)
for y in range(img_rgb.shape[0]):
    for x in range(img_rgb.shape[1]):
        r, g, b = img_rgb[y, x]
        hist_r[int(r)] += 1
        hist_g[int(g)] += 1
        hist_b[int(b)] += 1

plt.figure(figsize=(12, 5))
plt.plot(hist_r, color='r', label='Red')
plt.plot(hist_g, color='g', label='Green')
plt.plot(hist_b, color='b', label='Blue')
plt.title("Color Histogram (RGB)")
plt.xlabel("Pixel Intensity")
plt.ylabel("Count")
plt.legend()
plt.savefig("color_histogram.png", dpi=300)
plt.close()

#灰度共生矩阵
def my_glcm(image, distance=1, angle=0):
    levels = 256
    glcm = np.zeros((levels, levels))
    dx = int(np.cos(angle))
    dy = int(np.sin(angle))
    h, w = image.shape
    for i in range(h):
        for j in range(w):
            x2 = j + dx * distance
            y2 = i + dy * distance
            if 0 <= x2 < w and 0 <= y2 < h:
                i_val = image[i, j]
                j_val = image[y2, x2]
                glcm[i_val, j_val] += 1
    glcm = glcm / np.sum(glcm)
    return glcm

def glcm_features(glcm):
    levels = glcm.shape[0]
    i, j = np.indices((levels, levels))
    contrast = np.sum((i - j)**2 * glcm)
    homogeneity = np.sum(glcm / (1 + np.abs(i - j)))
    energy = np.sum(glcm**2)
    mean_i = np.sum(i * glcm)
    mean_j = np.sum(j * glcm)
    std_i = np.sqrt(np.sum((i - mean_i)**2 * glcm))
    std_j = np.sqrt(np.sum((j - mean_j)**2 * glcm))
    correlation = np.sum((i - mean_i) * (j - mean_j) * glcm / (std_i * std_j + 1e-8))
    return {
        "Contrast": contrast,
        "Homogeneity": homogeneity,
        "Energy": energy,
        "Correlation": correlation
    }

glcm = my_glcm(img_gray, distance=1, angle=0)
features = glcm_features(glcm)
print("纹理特征：", features)

# 保存特征为 .npy 文件
np.save("texture_features.npy", features)

#保存结果图
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.imshow(img_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(filtered, cmap='gray')
plt.title("Filtered by Given Kernel")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(sobel_x, cmap='gray')
plt.title("Sobel X")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(sobel_mag, cmap='gray')
plt.title("Sobel Magnitude")
plt.axis("off")

plt.tight_layout()
plt.savefig("edge_results.png", dpi=300)
plt.close()