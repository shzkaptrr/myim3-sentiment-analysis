# 🇮🇩 MyIM3 Sentiment Analysis: IndoBERT vs. LSTM Benchmark

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📋 Tentang Proyek
Proyek ini bertujuan untuk melakukan analisis sentimen (Positif vs. Negatif) pada ulasan aplikasi **MyIM3** di Google Play Store.

Fokus utama eksperimen ini adalah membandingkan kinerja antara arsitektur Deep Learning modern (**Transformer/BERT**) melawan arsitektur sekuensial klasik (**LSTM**) untuk melihat seberapa besar dampak *Pre-trained Language Model* pada dataset bahasa Indonesia yang *noisy* (banyak singkatan dan bahasa gaul).

## 📊 Dataset
Dataset diambil dari Kaggle: **[10k MyIM3 App Reviews](https://www.kaggle.com/datasets/ucupsedaya/10k-myim3-app-reviews)**.

* **Total Data:** 10.000 Ulasan
* **Preprocessing:** Pembersihan regex (hapus hashtag, mention, url) & Labeling Biner.
* **Split Data:** 64% Train, 16% Validation, 20% Test.
* **Distribusi Label:** Seimbang (~51% Negatif, ~49% Positif).

## 🏗️ Model yang Diuji

Kami menguji tiga skenario model:

1.  **Transformer (IndoBERT):** Menggunakan `indobenchmark/indobert-base-p2` yang di-*fine-tune*. Ini adalah model BERT yang dilatih khusus dengan korpus bahasa Indonesia yang masif.
2.  **LSTM + FastText (cc.id):** Model Bi-LSTM yang menggunakan *Pre-trained Word Embeddings* dari FastText (Common Crawl Indonesian) sebagai *frozen layer*.
3.  **LSTM (From Scratch):** Model Bi-LSTM standar dengan layer Embedding yang dilatih dari nol.

## 🏆 Hasil Benchmark

1. IndoBert
   <img width="453" height="175" alt="image" src="https://github.com/user-attachments/assets/afe5a074-6bd6-463c-8fb0-eafd2bf3b650" />

2. LSTM
   <img width="463" height="171" alt="image" src="https://github.com/user-attachments/assets/2061ab1f-5cb3-477d-8bd3-2d9ebfdecbfd" />

3. LSTM + FastText
   <img width="466" height="170" alt="image" src="https://github.com/user-attachments/assets/2a816d88-6709-407b-8bba-79d60912e2fa" />




Evaluasi dilakukan pada **2.000 data uji (Test Set)** yang tidak pernah dilihat model sebelumnya.

| Peringkat | Model | Akurasi (Accuracy) | F1-Score (Macro) |
| :---: | :--- | :---: | :---: |
| 🥇 | **Transformer (IndoBERT)** | **89.10%** | **0.8909** |
| 🥈 | **LSTM + FastText** | 88.35% | 0.8828 |
| 🥉 | **LSTM (Standard)** | 87.20% | 0.8719 |

### 💡 Insight
* **IndoBERT Unggul:** Model berbasis Transformer memberikan hasil terbaik karena kemampuannya memahami konteks kalimat secara mendalam (contextual embedding).
* **Efektivitas FastText:** Menambahkan *pre-trained embedding* (FastText) pada LSTM meningkatkan akurasi sekitar **+1.15%** dibandingkan melatih dari nol. Ini membuktikan bahwa transfer learning sangat berguna meskipun pada arsitektur RNN klasik.
* **Competitive Gap:** Selisih antara model "berat" (BERT) dan model "ringan" (LSTM+FastText) kurang dari 1%, menunjukkan bahwa untuk *deployment* di perangkat dengan resource rendah, LSTM+FastText masih menjadi alternatif yang sangat solid.

## 🛠️ Cara Menjalankan

### Prerequisites
Pastikan Anda memiliki library berikut:
```bash
pip install transformers datasets scikit-learn torch tensorflow pandas kagglehub tqdm
