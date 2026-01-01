import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import plotly.express as px


st.set_page_config(page_title="Clustering Visualizer", layout="wide")
st.title("🔍 Credit Card Customer Clustering App")
st.write("This interactive app lets you compare **K-Means** and **DBSCAN** clustering on the **CC GENERAL dataset**.")


st.sidebar.header("⚙️ Clustering Controls")

n_clusters = st.sidebar.slider("Number of K-Means Clusters", 2, 10, 5)
dbscan_eps = st.sidebar.slider("DBSCAN Epsilon (eps)", 0.1, 5.0, 0.8, 0.1)
dbscan_min_samples = st.sidebar.slider("DBSCAN Min Samples", 3, 50, 10)


file_path = "CC GENERAL.csv"
df = pd.read_csv(file_path)
df_clean = df.select_dtypes(include=[np.number]).dropna()

scaler = StandardScaler()
X = scaler.fit_transform(df_clean)


kmeans = KMeans(n_clusters=n_clusters, random_state=42)
kmeans_labels = kmeans.fit_predict(X)
kmeans_silhouette = silhouette_score(X, kmeans_labels)


dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
dbscan_labels = dbscan.fit_predict(X)
unique_labels = set(dbscan_labels)

if len(unique_labels) > 2:
    mask = dbscan_labels != -1
    dbscan_silhouette = silhouette_score(X[mask], dbscan_labels[mask])
else:
    dbscan_silhouette = None


pca = PCA(n_components=2)
X_2D = pca.fit_transform(X)

df_plot = pd.DataFrame({
    "PC1": X_2D[:,0],
    "PC2": X_2D[:,1],
    "KMeans Cluster": kmeans_labels.astype(str),
    "DBSCAN Cluster": dbscan_labels.astype(str)
})


st.subheader("📊 Clustering Metrics Comparison")
results = pd.DataFrame({
    "Method": ["K-Means", "DBSCAN"],
    "Clusters Found": [len(set(kmeans_labels)), len(unique_labels)],
    "Silhouette Score": [kmeans_silhouette, dbscan_silhouette]
})
st.dataframe(results)


st.subheader("🌀 Visualizations with PCA (2D)")

col1, col2 = st.columns(2)

with col1:
    st.write("### ➡️ K-Means Clusters")
    fig_kmeans = px.scatter(df_plot, x="PC1", y="PC2", color="KMeans Cluster",
                            title="K-Means Clustering Visualization", opacity=0.8)
    st.plotly_chart(fig_kmeans, use_container_width=True)

with col2:
    st.write("### ➡️ DBSCAN Clusters")
    fig_dbscan = px.scatter(df_plot, x="PC1", y="PC2", color="DBSCAN Cluster",
                            title="DBSCAN Clustering Visualization", opacity=0.8)
    st.plotly_chart(fig_dbscan, use_container_width=True)

st.subheader("📥 Download Results")
csv = results.to_csv(index=False).encode('utf-8')
st.download_button(label="Download Metrics as CSV", data=csv, file_name="clustering_results.csv")
