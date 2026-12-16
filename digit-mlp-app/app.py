from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from model import buat_model


@st.cache_resource
def muat_model():
    ckpt = torch.load(Path(__file__).parent / "model_digits.pth", weights_only=True)
    model = buat_model()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@st.cache_data
def data_test():
    X, y = load_digits(return_X_y=True)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    return X_test, y_test


def gambar_ke_fitur(file):
    """Ubah foto/gambar angka menjadi 64 piksel (8x8, nilai 0-16)."""
    img = Image.open(file).convert("RGBA")
    putih = Image.new("RGBA", img.size, "white")
    abu = Image.alpha_composite(putih, img).convert("L")
    arr = np.array(abu, dtype=float)
    if arr.mean() > 127:  # latar terang: balik agar angka jadi terang
        arr = 255 - arr
    arr[arr < arr.max() * 0.35] = 0  # buang bayangan/noise
    if arr.max() == 0:
        return None
    angka = Image.fromarray(arr.astype(np.uint8))
    angka = angka.crop(angka.getbbox())
    sisi = max(angka.size)
    kotak = ImageOps.pad(angka, (sisi, sisi), color=0)
    kecil = np.array(kotak.resize((8, 8), Image.Resampling.BOX), dtype=float)
    return (kecil / kecil.max() * 16).flatten()


def tampilkan_hasil(fitur):
    model, ckpt = muat_model()
    x = (torch.tensor(fitur) - ckpt["mean"]) / ckpt["scale"]
    with torch.no_grad():
        prob = torch.softmax(model(x.float().unsqueeze(0)), dim=1)[0]
    kiri, kanan = st.columns([1, 2])
    kiri.image((fitur.reshape(8, 8) / 16 * 255).astype(np.uint8),
               caption="Input 8x8 yang dibaca model", width=180)
    kiri.metric("Prediksi", int(prob.argmax()))
    kiri.write(f"Keyakinan: {prob.max().item():.1%}")
    kanan.bar_chart({"Probabilitas": prob.tolist()}, x_label="Angka")


st.set_page_config(page_title="Pengenal Angka Tulisan Tangan")
st.title("Pengenal angka tulisan tangan")
_, ckpt = muat_model()
st.write(f"Model MLP (PyTorch), akurasi data test {ckpt['akurasi']:.1%}.")

tab_upload, tab_sampel = st.tabs(["Upload gambar", "Coba data test"])
with tab_upload:
    file = st.file_uploader("Gambar satu angka (0-9), latar polos",
                            type=["png", "jpg", "jpeg"])
    if file:
        fitur = gambar_ke_fitur(file)
        if fitur is None:
            st.warning("Angka tidak terbaca. Coba gambar yang lebih kontras.")
        else:
            tampilkan_hasil(fitur)
with tab_sampel:
    X_test, y_test = data_test()
    i = st.slider("Nomor sampel", 0, len(X_test) - 1, 0)
    st.write(f"Label asli: {y_test[i]}")
    tampilkan_hasil(X_test[i])
