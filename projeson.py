import streamlit as st
import math
import cmath
import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# KISIM 2 FONKSİYONLARI 
# ==========================================
def kisim2_adim_a(V_R_line, L_per_km, C_per_km, A, B, C_param, D, pf, pf_tipi):
    V_R = (V_R_line * 1000) / np.sqrt(3) + 0j
    Z_c = np.sqrt(L_per_km / C_per_km)
    S2_3faz = ((V_R_line * 1000)**2) / Z_c
    S2_1faz = S2_3faz / 3

    aci = np.arccos(pf)
    if pf_tipi == "Kapasitif": aci = -aci

    P2_1faz = S2_1faz * pf
    Q2_1faz = S2_1faz * np.sin(aci)
    S2_kompleks = P2_1faz + 1j * Q2_1faz

    I_R = np.conj(S2_kompleks / V_R)
    V_S = A * V_R + B * I_R
    I_S = C_param * V_R + D * I_R

    S_S_1faz = V_S * np.conj(I_S)
    P_S_3faz = 3 * S_S_1faz.real
    Q_S_3faz = 3 * S_S_1faz.imag
    S_S_3faz = 3 * abs(S_S_1faz)
    pf_S = P_S_3faz / S_S_3faz

    V_R_bos = abs(V_S) / abs(A)
    regulasyon = ((V_R_bos - abs(V_R)) / abs(V_R)) * 100
    verim = ( (3 * P2_1faz) / P_S_3faz ) * 100

    return {
        "V_S_faz_faz_kV": (abs(V_S) * np.sqrt(3)) / 1000,
        "I_S_Amper": abs(I_S),
        "P_S_MW": P_S_3faz / 1e6,
        "Q_S_MVAr": Q_S_3faz / 1e6,
        "pf_S": pf_S,
        "Regulasyon_yuzde": regulasyon,
        "Verim_yuzde": verim
    }

def kisim2_adim_b(V_R_line, I_R, gamma_km, Z_c, hat_uzunlugu):
    V_R = (V_R_line * 1000) / np.sqrt(3) + 0j
    x_mesafeleri = np.linspace(0, hat_uzunlugu, 11) # 10 eşit parça (11 nokta)

    V_listesi_kV = []
    P_listesi_MW = []
    Q_listesi_MVAr = []

    for x in x_mesafeleri:
        d = hat_uzunlugu - x # Alıcı uçtan uzaklığa göre hiperbolik hesaplama
        V_x = V_R * np.cosh(gamma_km * d) + I_R * Z_c * np.sinh(gamma_km * d)
        I_x = I_R * np.cosh(gamma_km * d) + (V_R / Z_c) * np.sinh(gamma_km * d)

        S_x_1faz = V_x * np.conj(I_x)
        V_listesi_kV.append((abs(V_x) * np.sqrt(3)) / 1000)
        P_listesi_MW.append((3 * S_x_1faz.real) / 1e6)
        Q_listesi_MVAr.append((3 * S_x_1faz.imag) / 1e6)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 12))

    ax1.plot(x_mesafeleri, V_listesi_kV, marker='o', color='b')
    ax1.set_title("Hat Boyunca Gerilim Değişimi")
    ax1.set_xlabel("Mesafe (km)")
    ax1.set_ylabel("Gerilim (kV)")
    ax1.grid(True)

    ax2.plot(x_mesafeleri, P_listesi_MW, marker='s', color='g')
    ax2.set_title("Hat Boyunca Aktif Güç Değişimi")
    ax2.set_xlabel("Mesafe (km)")
    ax2.set_ylabel("Aktif Güç (MW)")
    ax2.grid(True)

    ax3.plot(x_mesafeleri, Q_listesi_MVAr, marker='^', color='r')
    ax3.set_title("Hat Boyunca Reaktif Güç Değişimi")
    ax3.set_xlabel("Mesafe (km)")
    ax3.set_ylabel("Reaktif Güç (MVAr)")
    ax3.grid(True)

    plt.tight_layout()
    return fig

def kisim2_adim_c(V_R_line, L_per_km, C_per_km, A, B, C_param, D, pf, pf_tipi):
    V_R = (V_R_line * 1000) / np.sqrt(3) + 0j
    Z_c = np.sqrt(L_per_km / C_per_km)

    S2_3faz_baz = ((V_R_line * 1000)**2) / Z_c
    S2_1faz_baz = S2_3faz_baz / 3

    aci = np.arccos(pf)
    if pf_tipi == "Kapasitif": aci = -aci

    P1_MW_listesi = []
    V1_kV_listesi = []
    k_carpanlari = np.arange(0.1, 1.6, 0.1)

    for k in k_carpanlari:
        S2_1faz_yeni = S2_1faz_baz * k
        P2_1faz = S2_1faz_yeni * pf
        Q2_1faz = S2_1faz_yeni * np.sin(aci)
        S2_kompleks = P2_1faz + 1j * Q2_1faz

        I_R = np.conj(S2_kompleks / V_R)
        V_S = A * V_R + B * I_R
        I_S = C_param * V_R + D * I_R

        P_S_3faz = 3 * (V_S * np.conj(I_S)).real
        P1_MW_listesi.append(P_S_3faz / 1e6)
        V1_kV_listesi.append((abs(V_S) * np.sqrt(3)) / 1000)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(P1_MW_listesi, V1_kV_listesi, marker='x', color='purple', linewidth=2)
    ax.set_title(f"P-V Eğrisi (Güç Katsayısı: {pf} {pf_tipi})")
    ax.set_xlabel("Hat Başı Aktif Güç P1 (MW)")
    ax.set_ylabel("Hat Başı Gerilimi V1 (kV)")
    ax.grid(True)
    return fig

def kisim2_adim_d(V_R_line, R_toplam, L_toplam, C_toplam, pf, pf_tipi, yuk_carpani, komp_yuzdesi, f=50):
    X_L_toplam = 2 * np.pi * f * L_toplam
    Y_toplam = 1j * 2 * np.pi * f * C_toplam

    X_c_eklenen = X_L_toplam * (komp_yuzdesi / 100)
    X_L_yeni = X_L_toplam - X_c_eklenen
    Z_yeni = R_toplam + 1j * X_L_yeni

    gamma_yeni = np.sqrt(Z_yeni * Y_toplam)
    Z_c_yeni = np.sqrt(Z_yeni / Y_toplam)

    A_yeni = np.cosh(gamma_yeni)
    B_yeni = Z_c_yeni * np.sinh(gamma_yeni)
    C_yeni = (1 / Z_c_yeni) * np.sinh(gamma_yeni)
    D_yeni = A_yeni

    V_R = (V_R_line * 1000) / np.sqrt(3) + 0j
    Z_c_orijinal = np.sqrt((R_toplam + 1j*X_L_toplam) / Y_toplam)
    S2_3faz_baz = ((V_R_line * 1000)**2) / abs(Z_c_orijinal)
    S2_1faz_yeni = (S2_3faz_baz * yuk_carpani) / 3

    aci = np.arccos(pf)
    if pf_tipi == "Kapasitif": aci = -aci
    S2_kompleks = (S2_1faz_yeni * pf) + 1j * (S2_1faz_yeni * np.sin(aci))

    I_R = np.conj(S2_kompleks / V_R)
    V_S = A_yeni * V_R + B_yeni * I_R
    I_S = C_yeni * V_R + D_yeni * I_R

    P_S_3faz = 3 * (V_S * np.conj(I_S)).real
    P_R_3faz = 3 * S2_kompleks.real

    V_R_bos = abs(V_S) / abs(A_yeni)
    regulasyon = ((V_R_bos - abs(V_R)) / abs(V_R)) * 100
    verim = (P_R_3faz / P_S_3faz) * 100
    return regulasyon, verim

# ==========================================
# ARAYÜZ
# ==========================================
st.set_page_config(page_title="Enerji İletim Hesaplayıcı", layout="wide", page_icon="⚡")

base_path = os.path.dirname(__file__)
logo_path = os.path.join(base_path, "kou_logo.jpg")

with st.sidebar:
    if os.path.exists(logo_path):
        st.image(logo_path, width=200)
    else:
        st.markdown("### 🏛️ KOCAELİ ÜNİVERSİTESİ")
        st.caption("Elektrik Mühendisliği Bölümü")
    st.title("👨‍💻 Proje Ekibi")
    st.divider()
    st.markdown("👥 **Grup 7 Üyeleri:**")
    st.markdown("1. Emir Ayaz - 230206038")
    st.markdown("2. Oğuz Kaan Gülhan - 230206064")
    st.markdown("3. Emre Kumbar - 230206012")
    st.markdown("4. Zeynep Berrak Erdem - 230206058")
    st.markdown("5. Nisa Neziroğlu - 230206026")
    st.markdown("6. İdil Uğrak - 230206018")
    st.markdown("7. Ömer Kağan Metin - 230206054")
    st.markdown("8. Kerem Şentürk - 230206082")

st.title("⚡ Enerji İletim Hatları Hesaplama Aracı")
st.subheader("Grup 7: Özel Hat Parametreleri ve Analiz (TA1 & 3B1)")
st.divider()

freq = 50.0
omega = 2 * math.pi * freq
epsilon_0 = 8.854e-12

col1, col2 = st.columns(2)
with col1:
    senaryo = st.radio("📌 Hesaplama Senaryosunu Seçin:",
                       ["154 kV - TA1 Çift Devre (Drake)",
                        "400 kV - 3B1 Tek Devre 2'li Demet (Rail)"])
with col2:
    uzunluk_km = st.number_input("📏 Hat Uzunluğu (km)", min_value=1.0, value=100.0, step=10.0)
    pf_degeri = st.number_input("⚡ Güç Katsayısı", min_value=0.80, max_value=1.00, value=0.95, step=0.01)
    pf_tipi = st.selectbox("🔄 Katsayı Tipi", ["Endüktif", "Kapasitif"])

st.divider()

if st.button("🚀 Parametreleri Hesapla ve Grafikleri Çiz", use_container_width=True):

    def dist(p1, p2):
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    if "154" in senaryo:
        V_R_line = 154.0
        cap_mm = 28.14
        GMR_mm = 11.38
        R_ac_ohm_km = 0.0715 # Drake için güncellendi

        r = (cap_mm / 2) / 1000
        Ds = GMR_mm / 1000

        # TA1 Çift Devre Gerçek Koordinatları (Orijin: Alt Travers Ortası)
        # Düşük Reaktans Dizilimi (Sol: A-B-C, Sağ: C'-B'-A')
        A_kord = (-3.5, 8.3);  C_prime = (3.5, 8.3)
        B_kord = (-4.7, 4.15); B_prime = (4.7, 4.15)
        C_kord = (-3.7, 0.0);  A_prime = (3.7, 0.0)

        D_AA = dist(A_kord, A_prime)
        D_BB = dist(B_kord, B_prime)
        D_CC = dist(C_kord, C_prime)

        D_Aeq_L = math.sqrt(Ds * D_AA)
        D_Beq_L = math.sqrt(Ds * D_BB)
        D_Ceq_L = math.sqrt(Ds * D_CC)
        gmr_L_eq = (D_Aeq_L * D_Beq_L * D_Ceq_L)**(1/3)

        D_Aeq_C = math.sqrt(r * D_AA)
        D_Beq_C = math.sqrt(r * D_BB)
        D_Ceq_C = math.sqrt(r * D_CC)
        gmr_C_eq = (D_Aeq_C * D_Beq_C * D_Ceq_C)**(1/3)

        D_ABeq = (dist(A_kord, B_kord) * dist(A_kord, B_prime) * dist(A_prime, B_kord) * dist(A_prime, B_prime))**0.25
        D_BCeq = (dist(B_kord, C_kord) * dist(B_kord, C_prime) * dist(B_prime, C_kord) * dist(B_prime, C_prime))**0.25
        D_CAeq = (dist(C_kord, A_kord) * dist(C_kord, A_prime) * dist(C_prime, A_kord) * dist(C_prime, A_prime))**0.25
        GMD = (D_ABeq * D_BCeq * D_CAeq)**(1/3)

        R_eq = R_ac_ohm_km / 2

    else:
        V_R_line = 400.0
        cap_mm = 29.59
        GMR_mm = 11.76
        R_ac_ohm_km = 0.0722
        d_demet = 0.45

        r = (cap_mm / 2) / 1000
        Ds = GMR_mm / 1000

        D_ab = 8.5
        D_bc = 8.5
        D_ca = 17.0
        GMD = (D_ab * D_bc * D_ca)**(1/3)

        gmr_L_eq = math.sqrt(Ds * d_demet)
        gmr_C_eq = math.sqrt(r * d_demet)

        R_eq = R_ac_ohm_km / 2

    L_mH_km = 0.2 * math.log(GMD / gmr_L_eq)
    C_nF_km = ((2 * math.pi * epsilon_0) / math.log(GMD / gmr_C_eq)) * 1000 * 1e9
    Z_ohm_km = complex(R_eq, omega * (L_mH_km * 1e-3))
    Y_S_km = complex(0, omega * (C_nF_km * 1e-9))

    gamma = cmath.sqrt(Z_ohm_km * Y_S_km)
    Zc = cmath.sqrt(Z_ohm_km / Y_S_km)

    A = cmath.cosh(gamma * uzunluk_km)
    D = A
    B = Zc * cmath.sinh(gamma * uzunluk_km)
    C_param = cmath.sinh(gamma * uzunluk_km) / Zc

    st.subheader("📌 Hat Parametreleri")
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.code(f"R : {R_eq:.4f} ohm/km\nL : {L_mH_km:.4f} mH/km\nC : {C_nF_km:.4f} nF/km\nZ : {Z_ohm_km.real:.4f} + j{Z_ohm_km.imag:.4f} ohm/km\nY : 0.0000 + j{Y_S_km.imag:.6f} S/km", language="text")
    with col_res2:
        st.code(f"A : {A.real:.5f} + j{A.imag:.5f}\nB : {B.real:.4f} + j{B.imag:.4f} ohm\nC : {C_param.real:.6f} + j{C_param.imag:.6f} S\nD : {D.real:.5f} + j{D.imag:.5f}", language="text")

    L_per_km = L_mH_km * 1e-3
    C_per_km = C_nF_km * 1e-9
    R_toplam = R_eq * uzunluk_km
    L_toplam = L_per_km * uzunluk_km
    C_toplam = C_per_km * uzunluk_km

    st.divider()
    st.header("📊 Hat Performans Analizi ve Grafikler")

    st.subheader("Hat Başı Değerleri ve Performans")
    sonuclar_a = kisim2_adim_a(V_R_line, L_per_km, C_per_km, A, B, C_param, D, pf_degeri, pf_tipi)

    # Dört sütun oluşturularak akım değeri eklendi
    col3, col4, col5, col6 = st.columns(4)
    col3.metric("Hat Başı Gerilimi (V1)", f"{sonuclar_a['V_S_faz_faz_kV']:.2f} kV")
    col4.metric("Hat Başı Akımı (I1)", f"{sonuclar_a['I_S_Amper']:.2f} A")
    col5.metric("Aktif Güç (P1)", f"{sonuclar_a['P_S_MW']:.2f} MW")
    col6.metric("Hat Verimi", f"% {sonuclar_a['Verim_yuzde']:.2f}")
    st.write(f"**Regülasyon:** % {sonuclar_a['Regulasyon_yuzde']:.2f} | **Reaktif Güç:** {sonuclar_a['Q_S_MVAr']:.2f} MVAr | **Güç Katsayısı:** {sonuclar_a['pf_S']:.3f}")

    st.divider()

    st.subheader("Hat Boyunca Değişim Grafikleri")
    V_R_kompleks = (V_R_line * 1000) / np.sqrt(3) + 0j
    S2_3faz = ((V_R_line * 1000)**2) / np.sqrt(L_per_km / C_per_km)
    S2_1faz = S2_3faz / 3
    aci_r = np.arccos(pf_degeri)
    if pf_tipi == "Kapasitif": aci_r = -aci_r
    S2_kompleks = (S2_1faz * pf_degeri) + 1j * (S2_1faz * np.sin(aci_r))
    I_R_orijinal = np.conj(S2_kompleks / V_R_kompleks)

    fig_b = kisim2_adim_b(V_R_line, I_R_orijinal, gamma, Zc, uzunluk_km)
    st.pyplot(fig_b)

    st.divider()

    st.subheader("P-V (Burun) Eğrisi")
    fig_c = kisim2_adim_c(V_R_line, L_per_km, C_per_km, A, B, C_param, D, pf_degeri, pf_tipi)
    st.pyplot(fig_c)

    st.divider()

    st.subheader("Seri Kompanzasyon Performansı")
    reg30_n, verim30_n = kisim2_adim_d(V_R_line, R_toplam, L_toplam, C_toplam, pf_degeri, pf_tipi, 1.0, 30)
    reg50_n, verim50_n = kisim2_adim_d(V_R_line, R_toplam, L_toplam, C_toplam, pf_degeri, pf_tipi, 1.0, 50)
    reg30_a, verim30_a = kisim2_adim_d(V_R_line, R_toplam, L_toplam, C_toplam, pf_degeri, pf_tipi, 10.0, 30)
    reg50_a, verim50_a = kisim2_adim_d(V_R_line, R_toplam, L_toplam, C_toplam, pf_degeri, pf_tipi, 10.0, 50)

    st.write(f"🟢 **Normal Yükte (S2):** %30 Komp. ➔ Verim: %{verim30_n:.2f} | Regülasyon: %{reg30_n:.2f}")
    st.write(f"🟢 **Normal Yükte (S2):** %50 Komp. ➔ Verim: %{verim50_n:.2f} | Regülasyon: %{reg50_n:.2f}")
    st.write(f"🔴 **Aşırı Yükte (10xS2):** %30 Komp. ➔ Verim: %{verim30_a:.2f} | Regülasyon: %{reg30_a:.2f}")
    st.write(f"🔴 **Aşırı Yükte (10xS2):** %50 Komp. ➔ Verim: %{verim50_a:.2f} | Regülasyon: %{reg50_a:.2f}")

    st.success("Tüm analizler başarıyla tamamlandı ve grafikler çizdirildi!")