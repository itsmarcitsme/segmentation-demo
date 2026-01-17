import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Customer Segmentation — Clustering", layout="wide")

@st.cache_data
def simulate(n=2500, seed=7):
    rng=np.random.default_rng(seed)
    age=rng.integers(18,78,n)
    income=rng.normal(33000,16000,n).clip(7000,200000)
    products=rng.poisson(2.2,n).clip(0,10)
    digital=rng.normal(0.55,0.25,n).clip(0,1)
    savings=rng.normal(12000,17000,n).clip(0,400000)
    cards=rng.poisson(1.4,n).clip(0,6)
    return pd.DataFrame({
        "age":age,
        "income":income,
        "products":products,
        "digital_usage":digital,
        "savings_balance":savings,
        "cards":cards
    })

def fit_kmeans(df, k):
    X=StandardScaler().fit_transform(df.values)
    km=KMeans(n_clusters=k, n_init=20, random_state=42)
    labels=km.fit_predict(X)
    sil=silhouette_score(X, labels) if k >= 2 else float("nan")
    out=df.copy()
    out["cluster"]=labels
    profile=out.groupby("cluster").mean(numeric_only=True).round(2)
    return out, profile, float(sil)

st.title("Customer Segmentation — Clustering (Demo)")
st.caption("Demo portfolio: clustering on synthetic customer features.")

left, right = st.columns([1,2])

with left:
    n = st.slider("Number of customers", 500, 8000, 2500, step=500)
    k = st.slider("Number of clusters (k)", 3, 8, 5)
    df = simulate(n=n)
    clustered, profile, sil = fit_kmeans(df, k)
    st.metric("Silhouette score", f"{sil:.3f}")
    st.write("Cluster profile (means):")
    st.dataframe(profile)

with right:
    st.subheader("Income distribution by cluster")
    fig = plt.figure(figsize=(7,4))
    clustered.boxplot(column="income", by="cluster")
    plt.title("Income by cluster")
    plt.suptitle("")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Sample customers")
    st.dataframe(clustered.sample(25, random_state=1), height=360)
