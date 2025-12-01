import cv2
import numpy as np

# 1. Baca gambar
img = cv2.imread('pohon_mangga.jpg')

# 2. Ubah ke ruang warna HSV (agar lebih mudah memisahkan warna)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 3. Tentukan rentang warna hijau untuk mangga
# Catatan: Anda mungkin perlu menyesuaikan angka ini agar pas dengan warna mangga spesifik
lower_green = np.array([35, 40, 40])   # Hijau kekuningan (terang)
upper_green = np.array([85, 255, 255]) # Hijau gelap

# 4. Buat Masker (Thresholding)
mask = cv2.inRange(hsv, lower_green, upper_green)

# (Opsional) Membersihkan noise kecil dengan operasi morfologi
kernel = np.ones((5,5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# 5. Simpan hasil sebagai PNG
cv2.imwrite('ground_truth_mask.png', mask)

print("Masker berhasil dibuat dan disimpan sebagai 'ground_truth_mask.png'")