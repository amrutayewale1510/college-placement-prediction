import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Page setup
st.set_page_config(page_title="College Placement Predictor", layout="wide")

# Load trained KNN model
with open("knn.pkl", "rb") as f:
    model = pickle.load(f)

st.markdown(
    "Enter a CGPA and an IQ score. The model finds the closest students from its training data and goes with the majority."
)

col1, col2 = st.columns([1, 1.4], gap="large")

with col1:
    cgpa = st.slider("CGPA", min_value=2.8, max_value=9.5, value=5.9, step=0.1)
    iq = st.slider("IQ", min_value=22, max_value=250, value=136, step=1)
    predict_btn = st.button("Predict placement", use_container_width=True, type="primary")

    if predict_btn:
        pred = model.predict(np.array([[cgpa, iq]]))[0]
        if pred == 1:
            st.success("Result: **Placed (Class 1)**")
        else:
            st.error("Result: **Not Placed (Class 0)**")

with col2:
    st.subheader("Where this student sits")
    st.caption("Each dot is a past student. The ring moves as you change the values.")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    
    # जर तुमच्या knn मॉडेलमध्ये ट्रेनिंग डेटा (_fit_X आणि _y) सेव्ह असेल तर तो आपोआप प्लॉट होईल:
    if hasattr(model, "_fit_X") and hasattr(model, "_y"):
        X_train = model._fit_X
        y_train = model._y
        ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], color="#c47a5e", alpha=0.8, label="Not Placed (0)")
        ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], color="#4a7bb7", alpha=0.8, label="Placed (1)")

    # तुम्ही स्लाइडरने निवडलेला सध्याचा विद्यार्थी (काळी रिंग)
    ax.scatter([cgpa], [iq], s=180, facecolors="none", edgecolors="black", linewidths=2.2, zorder=5)
    ax.scatter([cgpa], [iq], s=25, color="black", zorder=5)

    ax.set_xlabel("CGPA")
    ax.set_ylabel("IQ")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)
