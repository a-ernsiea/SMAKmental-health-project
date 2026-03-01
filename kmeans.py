import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load data
df = pd.read_csv("SurveySMAK.csv")

# Pilih fitur psikologis
features = [
    "Seberapa banyak tugas sekolah yang kamu terima setiap minggu? ",
    "Sejauh mana kamu merasa beban akademik atau praktik mengganggu waktu istirahatmu?",
    "Saya merasa stres dengan kegiatan sekolah akhir-akhir ini",
    "Saya merasa cemas memikirkan nilai, ujian, atau praktik",
    "Saya merasa kelelahan secara mental setelah kegiatan sekolah",
    "Saya merasa tertekan memikirkan masa depan saya  "
]

X = df[features]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Cek silhouette buat nentuin cluster
for k in range(2,5):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f"Cluster {k} -> Silhouette Score: {score:.3f}")

# Pakai 3 cluster (misal terbaik)
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

print("\n=== PROFIL CLUSTER ===")
print(df.groupby("cluster")[features].mean())

print("\n=== DISTRIBUSI SMA vs SMK ===")
print(pd.crosstab(df["cluster"], df["Jenjang Pendidikan?"]))