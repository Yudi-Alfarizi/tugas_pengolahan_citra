import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. SETUP & UTILITY FUNCTIONS ---

def calculate_metrics(gt_mask, seg_mask):
    """
    Menghitung metrik evaluasi (IoU, Dice, Precision, Recall)
    """
    if gt_mask is None:
        return 0.0, 0.0, 0.0, 0.0

    # Resize seg_mask agar sama dengan gt_mask jika berbeda
    if seg_mask.shape != gt_mask.shape:
        seg_mask = cv2.resize(seg_mask, (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Binarisasi (pastikan nilai hanya 0 dan 1/255)
    seg_mask = (seg_mask > 127).astype(np.uint8)
    gt_mask = (gt_mask > 127).astype(np.uint8)

    # Hitung Intersection & Union
    intersection = np.logical_and(gt_mask, seg_mask)
    union = np.logical_or(gt_mask, seg_mask)

    TP = np.sum(intersection)
    FP = np.sum(np.logical_and(seg_mask, np.logical_not(gt_mask)))
    FN = np.sum(np.logical_and(np.logical_not(seg_mask), gt_mask))
    
    smooth = 1e-6 

    IoU = (TP + smooth) / (np.sum(union) + smooth)
    Dice = (2. * TP + smooth) / (2. * TP + FP + FN + smooth)
    Precision = (TP + smooth) / (TP + FP + smooth)
    Recall = (TP + smooth) / (TP + FN + smooth)

    return IoU, Dice, Precision, Recall

def save_and_show_preprocessing(img, gaussian, median, output_folder):
    """Menampilkan dan menyimpan perbandingan noise reduction"""
    # Plotting
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(gaussian, cv2.COLOR_BGR2RGB))
    plt.title("Gaussian Blur (Smooth)")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(median, cv2.COLOR_BGR2RGB))
    plt.title("Median Blur (Tepi Tajam)")
    plt.axis('off')
    
    plt.suptitle("Perbandingan Teknik Noise Reduction")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'perbandingan_preprocessing.png')) # Simpan Plot
    plt.show()

    # Simpan file gambar individu
    cv2.imwrite(os.path.join(output_folder, '1_original.jpg'), img)
    cv2.imwrite(os.path.join(output_folder, '2_gaussian_blur.jpg'), gaussian)
    cv2.imwrite(os.path.join(output_folder, '3_median_blur.jpg'), median)

def save_and_show_segmentation(img, res_thresh, res_kmeans, mask_thresh, mask_kmeans, output_folder):
    """Menampilkan dan menyimpan perbandingan hasil segmentasi"""
    # Plotting
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(res_thresh, cv2.COLOR_BGR2RGB))
    plt.title("Metode 1: Adaptive Threshold")
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(cv2.cvtColor(res_kmeans, cv2.COLOR_BGR2RGB))
    plt.title("Metode 2: K-Means Clustering")
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.imshow(mask_thresh, cmap='gray')
    plt.title("Masker Threshold")
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(mask_kmeans, cmap='gray')
    plt.title("Masker K-Means")
    plt.axis('off')

    plt.suptitle("Perbandingan Metode Segmentasi")
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, 'perbandingan_segmentasi.png')) # Simpan Plot
    plt.show()

    # Simpan file gambar individu
    cv2.imwrite(os.path.join(output_folder, '4_mask_threshold.png'), mask_thresh)
    cv2.imwrite(os.path.join(output_folder, '5_result_threshold.jpg'), res_thresh)
    cv2.imwrite(os.path.join(output_folder, '6_mask_kmeans.png'), mask_kmeans)
    cv2.imwrite(os.path.join(output_folder, '7_result_kmeans.jpg'), res_kmeans)

def create_comparison_chart(metrics1, metrics2, output_folder):
    """Membuat dan menyimpan grafik perbandingan metrik"""
    labels = ['IoU', 'Dice', 'Precision', 'Recall']
    
    x = np.arange(len(labels))  # Lokasi label
    width = 0.35  # Lebar batang

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, metrics1, width, label='Adaptive Threshold')
    rects2 = ax.bar(x + width/2, metrics2, width, label='K-Means Clustering')

    # Tambahkan teks label, judul, dan kustomisasi sumbu
    ax.set_ylabel('Skor')
    ax.set_title('Perbandingan Evaluasi Metrik Segmentasi')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.1) # Batas y axis agar grafik rapi (0 sampai 1.1)

    # Fungsi label nilai di atas batang
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig(os.path.join(output_folder, 'grafik_evaluasi.png'))
    plt.show()

# --- 2. MAIN PROCESSING ---

IMAGE_FILE = 'pohon_mangga.jpg'
GROUND_TRUTH_FILE = 'ground_truth_mask.png'
OUTPUT_FOLDER = 'hasil' # Nama folder output
K_CLUSTERS = 3

# Buat folder output jika belum ada
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
print(f"Folder penyimpanan disiapkan: {os.path.abspath(OUTPUT_FOLDER)}")

try:
    img = cv2.imread(IMAGE_FILE)
    if img is None: raise FileNotFoundError(f"File {IMAGE_FILE} tidak ditemukan.")
    gt_mask = cv2.imread(GROUND_TRUTH_FILE, cv2.IMREAD_GRAYSCALE)
except Exception as e:
    print(f"Error: {e}")
    img = np.zeros((100,100,3), dtype=np.uint8)
    gt_mask = np.zeros((100,100), dtype=np.uint8)

# --- TUGAS 1: PREPROCESSING ---
gaussian_blur = cv2.GaussianBlur(img, (5, 5), 0)
median_blur = cv2.medianBlur(img, 5)

# Tampilkan dan Simpan Preprocessing
save_and_show_preprocessing(img, gaussian_blur, median_blur, OUTPUT_FOLDER)

# Konversi ke HSV dan Normalisasi
hsv_image = cv2.cvtColor(median_blur, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv_image)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
v_normalized = clahe.apply(v)
hsv_merge = cv2.merge([h, s, v_normalized])
normalized_img = cv2.cvtColor(hsv_merge, cv2.COLOR_HSV2BGR)

# --- TUGAS 2: SEGMENTASI ---

# A. Adaptive Thresholding
gray_img = cv2.cvtColor(normalized_img, cv2.COLOR_BGR2GRAY)
thresh_mask = cv2.adaptiveThreshold(gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                    cv2.THRESH_BINARY_INV, 11, 2)
kernel = np.ones((3,3), np.uint8)
thresh_mask = cv2.morphologyEx(thresh_mask, cv2.MORPH_OPEN, kernel)
result_thresh = cv2.bitwise_and(img, img, mask=thresh_mask)

# B. K-Means Clustering (DIPERBAIKI)
pixel_values = median_blur.reshape((-1, 3))
pixel_values = np.float32(pixel_values)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
ret, labels, centers = cv2.kmeans(pixel_values, K_CLUSTERS, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
centers = np.uint8(centers)

# Cari cluster buah (paling terang)
cluster_intensities = [np.mean(centers[i]) for i in range(K_CLUSTERS)]
fruit_cluster_id = np.argmax(cluster_intensities)

# [FIX] Cara membuat mask yang benar agar dimensi sesuai
# Buat array mask kosong dengan ukuran yang sama dengan label (flat/1D) terlebih dahulu
labels_flat = labels.flatten()
mask_flat = np.zeros_like(labels_flat, dtype=np.uint8)

# Isi nilai 255 hanya pada posisi yang label-nya sesuai dengan fruit_cluster_id
mask_flat[labels_flat == fruit_cluster_id] = 255

# Reshape (kembalikan bentuk) ke dimensi asli gambar (Height, Width)
kmeans_mask = mask_flat.reshape((img.shape[0], img.shape[1]))

result_kmeans = cv2.bitwise_and(img, img, mask=kmeans_mask)

# Tampilkan dan Simpan Segmentasi
save_and_show_segmentation(img, result_thresh, result_kmeans, thresh_mask, kmeans_mask, OUTPUT_FOLDER)

# --- TUGAS 3: EVALUASI & GRAFIK ---
if gt_mask is not None:
    iou1, dice1, prec1, rec1 = calculate_metrics(gt_mask, thresh_mask)
    iou2, dice2, prec2, rec2 = calculate_metrics(gt_mask, kmeans_mask)

    print("\n" + "="*40)
    print("HASIL EVALUASI METRIK")
    print("="*40)
    print(f"{'Metrik':<15} | {'Adaptive Thresh':<15} | {'K-Means':<15}")
    print("-" * 50)
    print(f"{'IoU':<15} | {iou1:.4f}          | {iou2:.4f}")
    print(f"{'Dice Score':<15} | {dice1:.4f}          | {dice2:.4f}")
    print(f"{'Precision':<15} | {prec1:.4f}          | {prec2:.4f}")
    print(f"{'Recall':<15} | {rec1:.4f}          | {rec2:.4f}")
    print("-" * 50)
    
    winner = "K-Means" if dice2 > dice1 else "Adaptive Threshold"
    print(f"Kesimpulan: Metode {winner} lebih baik berdasarkan skor Dice.")

    # Buat Grafik Perbandingan
    metrics_method1 = [iou1, dice1, prec1, rec1]
    metrics_method2 = [iou2, dice2, prec2, rec2]
    create_comparison_chart(metrics_method1, metrics_method2, OUTPUT_FOLDER)
    print(f"\nGrafik dan citra hasil telah disimpan di folder: {OUTPUT_FOLDER}")

else:
    print("Ground truth mask tidak ditemukan, evaluasi dilewati.")