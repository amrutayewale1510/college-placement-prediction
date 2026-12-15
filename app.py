import pickle
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

st.set_page_config(page_title="College Placement Predictor", layout="wide")

with open("knn.pkl", "rb") as f:
    model = pickle.load(f)

st.markdown(
    "Enter a CGPA and an IQ score. The model finds the closest students from its training data and goes with the majority."
)

col1, col2 = st.columns([1, 1.4], gap="large")

with col1:
    cgpa = st.slider("CGPA", min_value=2.8, max_value=9.5, value=5.9, step=0.1)
    iq = st.slider("IQ", min_value=22, max_value=250, value=136, step=1)
    predict_btn = st.button("Predict placement", use_container_width=True)

    if predict_btn:
        pred = model.predict(np.array([[cgpa, iq]]))[0]
        if pred == 1:
            st.success("Prediction: **Placed (Class 1)**")
        else:
            st.warning("Prediction: **Not Placed (Class 0)**")

with col2:
    st.subheader("Where this student sits")
    st.caption(
        "Each dot is a past student. The ring moves as you change the values."
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.8))

    if hasattr(model, "_fit_X") and hasattr(model, "_y"):
        X_train = model._fit_X
        y_train = model._y
        ax.scatter(
            X_train[y_train == 0, 0],
            X_train[y_train == 0, 1],
            color="#c47a5e",
            alpha=0.85,
            s=35,
        )
        ax.scatter(
            X_train[y_train == 1, 0],
            X_train[y_train == 1, 1],
            color="#4a7bb7",
            alpha=0.85,
            s=35,
        )

    ax.scatter(
        [cgpa],
        [iq],
        s=220,
        facecolors="none",
        edgecolors="black",
        linewidths=2.2,
        zorder=5,
    )
    ax.scatter([cgpa], [iq], s=30, color="black", zorder=6)

    ax.set_xlabel("CGPA")
    ax.set_ylabel("IQ")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    st.pyplot(fig)
