import streamlit as st
import pickle

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="wide"
)

# -------------------------------
# Load Model
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
<style>

.main{
    background-color:#f5f7fa;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:white;
}

.subtitle{
    text-align:center;
    font-size:18px;
    color:white;
}

.header{
    background:linear-gradient(90deg,#0F2027,#203A43,#2C5364);
    padding:30px;
    border-radius:15px;
    margin-bottom:25px;
}

.stButton>button{
    width:100%;
    background:linear-gradient(90deg,#1f77b4,#00c6ff);
    color:white;
    font-size:18px;
    font-weight:bold;
    border:none;
    border-radius:10px;
    padding:12px;
}

.stButton>button:hover{
    background:linear-gradient(90deg,#0052D4,#4364F7);
    color:white;
}

.result{
    padding:20px;
    border-radius:12px;
    text-align:center;
    font-size:28px;
    font-weight:bold;
}

.footer{
    text-align:center;
    color:gray;
    padding-top:40px;
    font-size:15px;
}

/* --- Responsive CSS --- */

/* Tablet (768px - 1024px) */
@media (max-width: 1024px) {
    .header {
        padding: 20px;
        margin-bottom: 15px;
    }
    .title {
        font-size: 32px;
    }
    .subtitle {
        font-size: 16px;
    }
    .result {
        padding: 15px;
        font-size: 24px;
    }
    .footer {
        padding-top: 20px;
    }
}

/* Mobile (<768px) */
@media (max-width: 768px) {
    .header {
        padding: 15px;
        margin-bottom: 10px;
    }
    .title {
        font-size: 26px;
    }
    .subtitle {
        font-size: 14px;
    }
    
    /* Text Area Adjustments */
    .stTextArea textarea {
        height: 170px !important;
        width: 100% !important;
        max-width: 100% !important;
    }
    
    /* Button Adjustments */
    .stButton>button {
        width: 100% !important;
        max-width: 100% !important;
    }
    
    /* General Width Resets */
    div[data-testid="stBlock"] {
        width: 100% !important;
        max-width: 100% !important;
    }
    
    .result {
        padding: 15px;
        font-size: 20px;
    }
    .footer {
        padding-top: 15px;
        font-size: 12px;
    }
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# Header
# -------------------------------
st.markdown("""
<div class="header">
<div class="title">📧 Spam Email Detection System</div>
<div class="subtitle">
AI Powered Email Classification using Logistic Regression
</div>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# Main Layout
# -------------------------------
col1, col2 = st.columns([3,1])

with col1:

    st.subheader("✉ Enter Your Email / SMS")

    message = st.text_area(
        "",
        height=220,
        placeholder="Type or paste your email/SMS here..."
    )

    predict = st.button("🔍 Detect Spam")

with col2:

    st.markdown("### 💡 Tips")
    st.success("✔ Enter complete message")
    st.success("✔ Works for SMS & Emails")
    st.success("✔ Instant Prediction")

# -------------------------------
# Prediction
# -------------------------------
if predict:

    if message.strip()=="":

        st.warning("⚠ Please enter a message.")

    else:

        data = vectorizer.transform([message])

        prediction = model.predict(data)

        st.markdown("## Prediction Result")

        if prediction[0]==1:

            st.markdown("""
            <div class="result"
            style="background:#ffebee;color:#d32f2f;">
            🚫 SPAM MESSAGE
            </div>
            """,unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result"
            style="background:#e8f5e9;color:#2e7d32;">
            ✅ NOT SPAM
            </div>
            """,unsafe_allow_html=True)

# -------------------------------
# Footer
# -------------------------------
st.markdown("""
<hr>
<div class="footer">
Developed by <b>Yeshwanth</b> ❤️ <br>
Spam Email Detection Using Machine Learning
</div>
""", unsafe_allow_html=True)
