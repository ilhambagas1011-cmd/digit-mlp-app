# Pengenal Angka Tulisan Tangan (MLP)

Aplikasi Streamlit untuk mengklasifikasikan angka 0-9 memakai MLP PyTorch
(64-64-32-10) yang dilatih pada dataset `load_digits` scikit-learn.

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py

## File
- `app.py`: user interface
- `model.py`: arsitektur model
- `train.py`: pelatihan model (Google Colab)
- `model_digits.pth`: model hasil pelatihan

Catatan: gambar upload diperkecil ke 8x8, sehingga akurasinya bisa lebih
rendah daripada akurasi data test.
