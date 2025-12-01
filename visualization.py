import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
import tempfile

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(page_title="📊 Visualization Studio", layout="wide")

# ================================
# GLOBAL STYLES
# ================================
st.markdown("""
<style>
html, body {
    background-color: #0d0d0d;
}
.main-title {
    text-align:center;
    font-size:50px;
    font-family:'Poppins', sans-serif;
    background: linear-gradient(90deg, #ff6a00, #ee0979);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight:800;
    margin-bottom:5px;
}
.sub-title {
    text-align:center;
    font-size:22px;
    color:#d1d5db;
    font-family:'Poppins', sans-serif;
    margin-bottom:30px;
}
.section-title {
    font-size:28px;
    font-family:'Poppins';
    font-weight:700;
    color:#00e5ff;
    padding:10px;
    margin-top:30px;
    border-left:5px solid #00e5ff;
}
.chart-card {
    background: #1a1a1a;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 0px 20px rgba(0,255,255,0.1);
    margin-bottom:30px;
}
</style>
""", unsafe_allow_html=True)

# ================================
# HEADER
# ================================
st.markdown("<h1 class='main-title'>✨ Visualization Studio</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Explore, analyze and visualize your processed dataset in style ⚡</p>", unsafe_allow_html=True)

# ================================
# CHECK DATA
# ================================
if "cleaned_data" not in st.session_state or st.session_state.cleaned_data is None:
    st.error("⚠️ No dataset found! Please upload & process data on the Home page.")
    st.stop()

df = st.session_state.cleaned_data

st.markdown("<h2 class='section-title'>📄 Data Preview</h2>", unsafe_allow_html=True)
st.dataframe(df, use_container_width=True)

# ================================
# HELPER : SAVE PDF
# ================================
def save_chart_to_pdf(fig, pdf_title="Visualization Report"):
    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp_img = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    fig.savefig(temp_img.name, dpi=300, bbox_inches='tight')

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=16)
    pdf.cell(200, 10, txt=pdf_title, ln=True, align="C")
    pdf.ln(10)
    pdf.image(temp_img.name, x=10, y=30, w=180)
    pdf.output(temp_pdf.name)
    return temp_pdf.name

# ================================
# HELPER : TOP 5 CATEGORIES
# ================================
def get_top5(df, col):
    return df[col].value_counts().head(5)

# ================================
# TOGGLE FOR TOP-5 MODE
# ================================
top5_mode = st.checkbox("🔝 Show only Top-5 categories (for categorical charts)")

# ================================
# CHART OPTIONS
# ================================
st.markdown("<h2 class='section-title'>📊 Choose a Visualization</h2>", unsafe_allow_html=True)

visual_options = st.selectbox("Select Visualization Type", [
    "Bar Chart",
    "Line Chart",
    "Scatter Plot",
    "Heat Map",
    "Box Plot",
    "Histogram",
    "Pair Plot",
    "Correlation Matrix",
    "Violin Plot",
    "Pie Chart",
    "Bubble Chart"
])

numeric_cols = df.select_dtypes(include=['float64','int64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object','category']).columns.tolist()

# ================================
# CHART RENDERING
# ================================

st.markdown("<div class='chart-card'>", unsafe_allow_html=True)

# -------- BAR CHART --------
if visual_options == "Bar Chart":
    x = st.selectbox("Select X-axis", df.columns)
    y = st.selectbox("Select Y-axis", numeric_cols)

    df_plot = df
    if top5_mode and df[x].dtype == "object":
        df_plot = df[df[x].isin(get_top5(df, x).index)]

    if st.button("Generate Bar Chart"):
        fig, ax = plt.subplots()
        sns.barplot(x=df_plot[x], y=df_plot[y], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Bar Chart")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "bar_chart.pdf")

# -------- LINE CHART --------
elif visual_options == "Line Chart":
    x = st.selectbox("Select X-axis", df.columns)
    y = st.selectbox("Select Y-axis", numeric_cols)
    df_plot = df

    if top5_mode and df[x].dtype == "object":
        df_plot = df[df[x].isin(get_top5(df, x).index)]

    if st.button("Generate Line Chart"):
        fig, ax = plt.subplots()
        sns.lineplot(x=df_plot[x], y=df_plot[y], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Line Chart")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "line_chart.pdf")

# -------- SCATTER PLOT --------
elif visual_options == "Scatter Plot":
    x = st.selectbox("Select X-axis", df.columns)
    y = st.selectbox("Select Y-axis", df.columns)

    df_plot = df
    if top5_mode:
        if df[x].dtype == "object":
            df_plot = df_plot[df_plot[x].isin(get_top5(df, x).index)]
        if df[y].dtype == "object":
            df_plot = df_plot[df_plot[y].isin(get_top5(df, y).index)]

    if st.button("Generate Scatter Plot"):
        fig, ax = plt.subplots()
        sns.scatterplot(x=df_plot[x], y=df_plot[y], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Scatter Plot")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "scatter_plot.pdf")

# -------- HEATMAP --------
elif visual_options == "Heat Map":
    if st.button("Generate Heat Map"):
        fig, ax = plt.subplots()
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Heatmap")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "heatmap.pdf")

# -------- BOX PLOT --------
elif visual_options == "Box Plot":
    x = st.selectbox("Select X-axis (categorical)", categorical_cols)
    y = st.selectbox("Select Y-axis (numeric)", numeric_cols)

    df_plot = df[df[x].isin(get_top5(df, x).index)] if top5_mode else df

    if st.button("Generate Box Plot"):
        fig, ax = plt.subplots()
        sns.boxplot(x=df_plot[x], y=df_plot[y], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Box Plot")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "box_plot.pdf")

# -------- HISTOGRAM --------
elif visual_options == "Histogram":
    x = st.selectbox("Select Numeric Column", numeric_cols)

    if st.button("Generate Histogram"):
        fig, ax = plt.subplots()
        sns.histplot(df[x], kde=True, ax=ax)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Histogram")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "histogram.pdf")

# -------- PAIR PLOT --------
elif visual_options == "Pair Plot":
    if st.button("Generate Pair Plot"):
        fig = sns.pairplot(df)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig.fig, "Pair Plot")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "pair_plot.pdf")

# -------- CORRELATION MATRIX --------
elif visual_options == "Correlation Matrix":
    if st.button("Generate Correlation Matrix"):
        fig, ax = plt.subplots()
        sns.heatmap(df.corr(), annot=True, cmap="viridis", ax=ax)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Correlation Matrix")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "corr_matrix.pdf")

# -------- VIOLIN PLOT --------
elif visual_options == "Violin Plot":
    x = st.selectbox("Select Category Column", categorical_cols)
    y = st.selectbox("Select Numeric Column", numeric_cols)

    df_plot = df[df[x].isin(get_top5(df, x).index)] if top5_mode else df

    if st.button("Generate Violin Plot"):
        fig, ax = plt.subplots()
        sns.violinplot(x=df_plot[x], y=df_plot[y], ax=ax)
        plt.xticks(rotation=45)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Violin Plot")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "violin_plot.pdf")

# -------- PIE CHART --------
elif visual_options == "Pie Chart":
    x = st.selectbox("Select Category Column", categorical_cols)

    top_data = get_top5(df, x) if top5_mode else df[x].value_counts()

    if st.button("Generate Pie Chart"):
        fig, ax = plt.subplots()
        top_data.plot.pie(autopct="%1.1f%%", startangle=90, ax=ax)
        ax.set_ylabel("")
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Pie Chart")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "pie_chart.pdf")

# -------- BUBBLE CHART --------
elif visual_options == "Bubble Chart":
    x = st.selectbox("Select X-axis", df.columns)
    y = st.selectbox("Select Y-axis", df.columns)
    size = st.selectbox("Select Bubble Size (numeric)", numeric_cols)

    df_plot = df
    if top5_mode:
        if df[x].dtype == "object":
            df_plot = df_plot[df_plot[x].isin(get_top5(df, x).index)]
        if df[y].dtype == "object":
            df_plot = df_plot[df_plot[y].isin(get_top5(df, y).index)]

    if st.button("Generate Bubble Chart"):
        fig, ax = plt.subplots()
        sns.scatterplot(
            x=df_plot[x], 
            y=df_plot[y], 
            size=df_plot[size],
            sizes=(20, 200),
            ax=ax
        )
        plt.xticks(rotation=45)
        st.pyplot(fig)

        pdf = save_chart_to_pdf(fig, "Bubble Chart")
        st.download_button("📄 Download PDF", open(pdf, "rb"), "bubble_chart.pdf")

st.markdown("</div>", unsafe_allow_html=True)
