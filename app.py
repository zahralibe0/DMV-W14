import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# =====================================================
# 1. KONFIGURASI
# =====================================================
st.set_page_config(
    page_title="Naive Bayes - Ketepatan Waktu",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #F7F9FC; }
    .block-container { padding-top: 2rem; }
    div[data-testid="stMetric"] {
        background: white;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #E5E7EB;
    }
    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(110deg, #102A43, #286A8C);
        color: white;
        margin-bottom: 24px;
    }
    .hero h1 { color: white; }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 2. DATASET
# =====================================================
data = {
    "No": range(1, 15),
    "Cuaca": [
        "Cerah", "Cerah", "Mendung", "Hujan", "Hujan", "Hujan",
        "Mendung", "Cerah", "Cerah", "Hujan", "Cerah", "Mendung",
        "Mendung", "Hujan"
    ],
    "Jarak_Kos": [
        "Dekat", "Dekat", "Dekat", "Sedang", "Jauh", "Jauh",
        "Jauh", "Sedang", "Dekat", "Sedang", "Sedang", "Sedang",
        "Dekat", "Sedang"
    ],
    "Jam_Bangun": [
        "Pagi", "Siang", "Pagi", "Pagi", "Pagi", "Siang",
        "Pagi", "Siang", "Pagi", "Pagi", "Siang", "Pagi",
        "Pagi", "Siang"
    ],
    "Transportasi": [
        "Jalan_Kaki", "Motor", "Motor", "Angkutan_Umum",
        "Motor", "Motor", "Angkutan_Umum", "Motor", "Jalan_Kaki",
        "Jalan_Kaki", "Motor", "Angkutan_Umum", "Motor",
        "Angkutan_Umum"
    ],
    "Status": [
        "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu",
        "Terlambat", "Terlambat", "Tepat_Waktu", "Terlambat",
        "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu", "Tepat_Waktu",
        "Tepat_Waktu", "Terlambat"
    ]
}
df = pd.DataFrame(data)
fitur = ["Cuaca", "Jarak_Kos", "Jam_Bangun", "Transportasi"]
target = "Status"

# =====================================================
# 3. ENCODING DAN PEMBAGIAN DATA
# =====================================================
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(df[fitur]).astype(int)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(df[target])

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded,
    test_size=0.30,
    random_state=42,
    stratify=y_encoded
)

n_categories = [len(categories) for categories in encoder.categories_]

# =====================================================
# 4. SIDEBAR DAN MODEL
# =====================================================
st.sidebar.title("🎓 NB ANALYTICS")
st.sidebar.caption("Student Attendance Prediction")
st.sidebar.divider()

menu = st.sidebar.radio(
    "NAVIGASI",
    [
        "Overview",
        "Data Exploration",
        "Naive Bayes Analysis",
        "Model Evaluation",
        "Prediction"
    ]
)

st.sidebar.divider()
alpha = st.sidebar.slider(
    "Laplace Smoothing (Alpha)",
    min_value=0.1, max_value=5.0, value=1.0, step=0.1
)

model = CategoricalNB(alpha=alpha, min_categories=n_categories)
model.fit(X_train, y_train)

final_model = CategoricalNB(alpha=alpha, min_categories=n_categories)
final_model.fit(X_encoded, y_encoded)

y_pred = model.predict(X_test)

# =====================================================
# 5. HEADER
# =====================================================
st.markdown("""
<div class="hero">
    <h1>Student Attendance Prediction</h1>
    <p>Dashboard Klasifikasi Ketepatan Waktu Mahasiswa</p>
    <p>Algoritma Categorical Naive Bayes</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# 6. OVERVIEW
# =====================================================
if menu == "Overview":
    st.subheader("Dashboard Overview")
    st.write("Ringkasan dataset dan distribusi status ketepatan waktu.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observasi", len(df))
    c2.metric("Tepat Waktu", int((df.Status == "Tepat_Waktu").sum()))
    c3.metric("Terlambat", int((df.Status == "Terlambat").sum()))
    c4.metric("Variabel Prediktor", len(fitur))

    st.divider()
    left, right = st.columns([1.25, 1])

    with left:
        st.markdown("### Dataset")
        st.dataframe(df, use_container_width=True, hide_index=True)

    with right:
        st.markdown("### Distribusi Target")
        counts = df["Status"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax, color=["#286A8C", "#E59B54"])
        ax.set_ylabel("Frekuensi")
        ax.set_xlabel("Status")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### Informasi Dataset")
    info = pd.DataFrame({
        "Variabel": df.columns,
        "Tipe": ["Numerik (ID)"] + ["Kategorik"] * 5,
        "Peran": ["Identifier"] + ["Prediktor"] * 4 + ["Target"]
    })
    st.dataframe(info, use_container_width=True, hide_index=True)

    a, b, c = st.columns(3)
    a.metric("Missing Values", int(df.isnull().sum().sum()))
    b.metric("Baris Duplikat", int(df.duplicated().sum()))
    c.metric("Jumlah Kelas Target", int(df.Status.nunique()))

# =====================================================
# 7. EKSPLORASI DATA
# =====================================================
elif menu == "Data Exploration":
    st.subheader("Exploratory Data Analysis")
    tab1, tab2, tab3 = st.tabs([
        "Analisis Univariat", "Analisis Bivariat", "Ringkasan Data"
    ])

    with tab1:
        variable = st.selectbox("Pilih variabel", fitur + ["Status"])
        freq = df[variable].value_counts()
        left, right = st.columns(2)

        with left:
            st.markdown("#### Tabel Frekuensi")
            st.dataframe(freq.rename("Frekuensi").to_frame())

        with right:
            st.markdown("#### Grafik Distribusi")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df, x=variable, hue=variable,
                          legend=False, ax=ax, palette="Blues")
            ax.set_title(f"Distribusi {variable}")
            ax.set_ylabel("Frekuensi")
            ax.tick_params(axis="x", rotation=20)
            st.pyplot(fig)
            plt.close(fig)

    with tab2:
        variable = st.selectbox("Pilih variabel prediktor", fitur, key="bivariat")
        table = pd.crosstab(df[variable], df[target])
        percentage = pd.crosstab(
            df[variable], df[target], normalize="index"
        ) * 100

        left, right = st.columns(2)
        with left:
            st.markdown("#### Frekuensi")
            st.dataframe(table)
        with right:
            st.markdown("#### Proporsi per Kategori (%)")
            st.dataframe(percentage.round(2))

        fig, ax = plt.subplots(figsize=(8, 4))
        table.plot(kind="bar", stacked=True, ax=ax,
                   color=["#286A8C", "#E59B54"])
        ax.set_title(f"{variable} terhadap Status")
        ax.set_ylabel("Frekuensi")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with tab3:
        st.markdown("#### Ringkasan Variabel Kategorik")
        st.dataframe(
            df[fitur + [target]].describe(include="all"),
            use_container_width=True
        )
        st.markdown("#### Frekuensi Kategori")
        for col in fitur:
            with st.expander(col):
                st.dataframe(df[col].value_counts().rename("Frekuensi").to_frame())

# =====================================================
# 8. ANALISIS NAIVE BAYES
# =====================================================
elif menu == "Naive Bayes Analysis":
    st.subheader("Analisis Probabilitas Naive Bayes")
    st.caption(
        "Probabilitas model di bawah dihitung dari data training "
        "dan menggunakan Laplace smoothing."
    )

    st.markdown("### 1. Prior Probability")
    prior = pd.Series(
        model.class_prior_,
        index=label_encoder.classes_,
        name="Probabilitas Prior"
    )
    st.dataframe(prior.to_frame())

    fig, ax = plt.subplots(figsize=(7, 3))
    prior.plot(kind="bar", ax=ax, color=["#286A8C", "#E59B54"])
    ax.set_ylabel("Probabilitas")
    ax.set_title("Prior Probability dari Data Training")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.markdown("### 2. Likelihood Probability")
    selected_variable = st.selectbox("Pilih variabel prediktor", fitur)
    idx = fitur.index(selected_variable)

    likelihood = pd.DataFrame(
        np.exp(model.feature_log_prob_[idx].T),
        index=label_encoder.classes_,
        columns=encoder.categories_[idx]
    )
    st.dataframe(likelihood.round(4), use_container_width=True)

    st.divider()
    st.markdown("### 3. Simulasi Posterior Probability")
    left, right = st.columns(2)
    with left:
        cuaca = st.selectbox("Cuaca", encoder.categories_[0], key="nb_cuaca")
        jarak = st.selectbox("Jarak Kos", encoder.categories_[1], key="nb_jarak")
    with right:
        jam = st.selectbox("Jam Bangun", encoder.categories_[2], key="nb_jam")
        transportasi = st.selectbox(
            "Transportasi", encoder.categories_[3], key="nb_transportasi"
        )

    if st.button("Hitung Posterior Probability"):
        sample = pd.DataFrame([{
            "Cuaca": cuaca,
            "Jarak_Kos": jarak,
            "Jam_Bangun": jam,
            "Transportasi": transportasi
        }])
        sample_encoded = encoder.transform(sample).astype(int)
        probabilities = final_model.predict_proba(sample_encoded)[0]
        posterior = pd.DataFrame({
            "Kelas": label_encoder.classes_,
            "Probabilitas Posterior": probabilities
        })
        st.dataframe(posterior.round(5), use_container_width=True)
        st.success(
            "Hasil klasifikasi: " +
            label_encoder.inverse_transform([int(np.argmax(probabilities))])[0]
        )

# =====================================================
# 9. EVALUASI MODEL
# =====================================================
elif menu == "Model Evaluation":
    st.subheader("Evaluasi Performa Model")

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1-Score", f"{f1 * 100:.2f}%")

    st.divider()
    left, right = st.columns(2)

    cm = confusion_matrix(
        y_test, y_pred,
        labels=np.arange(len(label_encoder.classes_))
    )

    with left:
        st.markdown("### Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_, ax=ax
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("### Classification Report")
        report = classification_report(
            y_test, y_pred,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            output_dict=True, zero_division=0
        )
        st.dataframe(pd.DataFrame(report).T.round(3))

    st.markdown("### Perbandingan Aktual dan Prediksi")
    result = pd.DataFrame({
        "Aktual": label_encoder.inverse_transform(y_test),
        "Prediksi": label_encoder.inverse_transform(y_pred)
    })
    result["Keterangan"] = np.where(
        result["Aktual"] == result["Prediksi"], "Benar", "Salah"
    )
    st.dataframe(result, use_container_width=True, hide_index=True)

    st.warning(
        "Dataset hanya berisi 14 observasi sehingga data uji sangat sedikit. "
        "Metrik evaluasi bersifat ilustratif dan belum cukup untuk "
        "menyimpulkan kemampuan generalisasi model."
    )

# =====================================================
# 10. PREDIKSI MAHASISWA
# =====================================================
elif menu == "Prediction":
    st.subheader("Simulasi Prediksi Ketepatan Waktu")
    st.write(
        "Masukkan karakteristik mahasiswa untuk memprediksi "
        "status ketepatan waktunya."
    )

    with st.form("prediction_form"):
        left, right = st.columns(2)
        with left:
            cuaca = st.selectbox(
                "Kondisi Cuaca", encoder.categories_[0], key="pred_cuaca"
            )
            jarak = st.selectbox(
                "Jarak Kos", encoder.categories_[1], key="pred_jarak"
            )
        with right:
            jam = st.selectbox(
                "Jam Bangun", encoder.categories_[2], key="pred_jam"
            )
            transportasi = st.selectbox(
                "Transportasi", encoder.categories_[3], key="pred_transportasi"
            )

        submit = st.form_submit_button(
            "Prediksi Status", use_container_width=True
        )

    if submit:
        sample = pd.DataFrame([{
            "Cuaca": cuaca,
            "Jarak_Kos": jarak,
            "Jam_Bangun": jam,
            "Transportasi": transportasi
        }])
        sample_encoded = encoder.transform(sample).astype(int)
        probabilities = final_model.predict_proba(sample_encoded)[0]
        prediction = final_model.predict(sample_encoded)[0]
        prediction_label = label_encoder.inverse_transform([prediction])[0]

        st.divider()
        st.markdown("### Hasil Prediksi")
        if prediction_label == "Tepat_Waktu":
            st.success("Prediksi: TEPAT WAKTU")
        else:
            st.error("Prediksi: TERLAMBAT")

        probability_df = pd.DataFrame({
            "Status": label_encoder.classes_,
            "Probabilitas (%)": probabilities * 100
        })

        left, right = st.columns(2)
        with left:
            st.markdown("#### Probabilitas Setiap Kelas")
            st.dataframe(probability_df.round(2), use_container_width=True)
        with right:
            st.markdown("#### Visualisasi Probabilitas")
            st.bar_chart(probability_df.set_index("Status"))

        st.markdown("#### Karakteristik Input")
        st.dataframe(sample, use_container_width=True, hide_index=True)

# =====================================================
# 11. FOOTER
# =====================================================
st.divider()
st.caption(
    "Student Attendance Prediction Dashboard | "
    "Categorical Naive Bayes | Educational Demonstration"
)
