import streamlit as st
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Color Palette Extractor", page_icon="🎨", layout="centered"
)

st.title("Color Palette Extractor")
st.markdown(
    "Upload sebuah gambar dan dapatkan **5 warna paling dominan** secara otomatis."
)

uploaded = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp", "gif"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    img_resized = img.resize((150, 150))
    pixels = np.array(img_resized).reshape(-1, 3)

    with st.spinner("Menganalisis warna dominan..."):
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        kmeans.fit(pixels)
        colors = kmeans.cluster_centers_.astype(int)

        labels = kmeans.labels_
        counts = np.bincount(labels)
        sorted_idx = np.argsort(-counts)
        colors = colors[sorted_idx]

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Gambar")
        st.image(img, use_container_width=True)

    with col2:
        st.subheader("5 Warna Dominan")
        for c in colors:
            hex_code = "#{:02x}{:02x}{:02x}".format(c[0], c[1], c[2])
            rgb_str = f"rgb({c[0]}, {c[1]}, {c[2]})"
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:12px;
                            border:1px solid #ddd; border-radius:10px;
                            padding:10px 14px; margin-bottom:8px;">
                    <div style="width:40px; height:40px; border-radius:6px;
                                background:{hex_code}; flex-shrink:0;
                                border:1px solid #ccc;"></div>
                    <div>
                        <div style="font-weight:600; font-family:monospace; font-size:15px;">{hex_code.upper()}</div>
                        <div style="font-size:12px; color:#666;">{rgb_str}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Palet Warna")
    swatch_html = (
        '<div style="display:flex; border-radius:10px; overflow:hidden; height:60px;">'
    )
    for c in colors:
        hex_code = "#{:02x}{:02x}{:02x}".format(c[0], c[1], c[2])
        swatch_html += f'<div style="flex:1; background:{hex_code};" title="{hex_code.upper()}"></div>'
    swatch_html += "</div>"
    st.markdown(swatch_html, unsafe_allow_html=True)

else:
    st.info("Belum ada gambar yang diupload. Silakan upload gambar di atas.")

st.markdown("---")
st.caption("Dibuat menggunakan Streamlit · K-Means Clustering · PIL")
