from numpy import number
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from PIL import Image
import io
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
# ==============================
# Page Configuration
# ==============================
st.set_page_config(page_title='Home - DataVision Studio', layout='wide')

# ==============================
# Title Section
# ==============================
st.markdown("""
<h1 style='
    text-align: center; 
    font-family: "Poppins", sans-serif; 
    font-size: 44px; 
    background: linear-gradient(90deg, #ff6a00, #ee0979);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    letter-spacing: 2px;
'>
✨ DataVision Studio
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<p style='
    text-align: center;
    color: #6b7280;
    font-family: "Poppins", sans-serif;
    font-size: 18px;
    letter-spacing: 0.5px;
'>
Clean, Preprocess, and transform your data in one place ⚡
</p>
""", unsafe_allow_html=True)

# ==============================
# Hide Sidebar & Footer
# ==============================
st.markdown("""
    <style>
    [data-testid="stSidebar"] {display: none;}
    [data-testid="collapsedControl"] {display: none;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ==============================
# Intro Feature Card
# ==============================
st.markdown("""
    <style>
    .feature-card {
        background: linear-gradient(145deg, #222, #333);
        border-radius: 15px;
        padding: 25px;
        text-align: center;
        color: #FFD700;
        font-family: "Poppins", sans-serif;
        width: 70%;
        margin: auto;
        margin-top: 20px;
        box-shadow: 0 0 15px rgba(255, 215, 0, 0.3);
        transition: all 0.3s ease-in-out;
    }
    .feature-card:hover {
        box-shadow: 0 0 25px rgba(255, 215, 0, 0.8);
        transform: scale(1.02);
    }
    </style>

    <div class="feature-card">
        <table style='margin: auto; text-align: left;'>
            <tr>
                <td style='font-size: 26px; padding: 10px;'>📁</td>
                <td style='font-size: 18px; padding: 10px;'>Upload your <b>dataset</b> (CSV)</td>
            </tr>
            <tr>
                <td style='font-size: 26px; padding: 10px;'>⚙️</td>
                <td style='font-size: 18px; padding: 10px;'>Clean and preprocess your <b>data instantly</b></td>
            </tr>
            <tr>
                <td style='font-size: 26px; padding: 10px;'>📤</td>
                <td style='font-size: 18px; padding: 10px;'>Export your <b>processed data</b></td>
            </tr>
        </table>
    </div>
""", unsafe_allow_html=True)

# ==============================
# File Upload Section
# ==============================
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None

uploaded_file = st.file_uploader("📂 Upload your CSV file", type=['csv'], key='file_uploader')

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state.uploaded_file = df
    st.success("✅ File uploaded successfully!")
    st.dataframe(df, use_container_width=True)
else:
    st.warning("⚠️ Please upload a CSV file to proceed.")

# ==============================
# Data Processing Section
# ==============================
st.markdown("""
<h1 style='
    text-align: center; 
    font-family: "Poppins", sans-serif; 
    font-size: 40px; 
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
'>
⚙️ Data Processing Functions
</h1>
""", unsafe_allow_html=True)

data_processing_options = st.selectbox(
    "Select a Data Processing Function",
    [
        "Label Encoding / One-Hot Encoding",
        "Missing Value Handling",
        "Feature Scaling / Normalization",
        "Duplicate Handling",
        "Outlier Detection & Removal",
        "Feature Transformation",
        "Column Operations",
        "Date/Time Processing",
        "Data Type Conversion",
    ]
)

# ==============================
# Label Encoding / One-Hot Encoding Section
# ==============================
if data_processing_options == "Label Encoding / One-Hot Encoding":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #6c63ff;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
💡 <b>Tip:</b> Use this tool to convert categorical variables into numeric form for better ML model performance.
    </div>
    """, unsafe_allow_html=True)

    # Check for uploaded data
    if st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()
        st.markdown("<h4>📊 Here is your data:</h4>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

        encoding_option = st.radio("Choose Encoding Method", ("Label Encoder", "One Hot Encoder"))

        # Label Encoder
        if encoding_option == "Label Encoder":
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            selected_col = st.selectbox("Select a column for Label Encoding", cat_cols)

            if st.button("Apply Label Encoding"):
                if selected_col:
                    le = LabelEncoder()
                    df[selected_col + "_encoded"] = le.fit_transform(df[selected_col].astype(str))
                    st.session_state.uploaded_file = df
                    st.success(f"✅ Label Encoding applied successfully on '{selected_col}'!")
                    st.dataframe(df, use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # Download option
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
                else:
                    st.warning("⚠️ Please select a column first!")

        # One Hot Encoder
        elif encoding_option == "One Hot Encoder":
            cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

            if len(cat_cols) == 0:
                st.warning("⚠️ No categorical columns found for One Hot Encoding.")
            else:
                columns = st.multiselect("Select Columns For One Hot Encoding", cat_cols)

                if st.button("Apply One Hot Encoding"):
                    if len(columns) > 0:
                        ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
                        encoded_data = ohe.fit_transform(df[columns].astype(str))
                        encoded_df = pd.DataFrame(encoded_data, columns=ohe.get_feature_names_out(columns))

                        # Combine encoded and non-encoded columns
                        new_df = pd.concat(
                            [df.drop(columns=columns).reset_index(drop=True),
                             encoded_df.reset_index(drop=True)],
                            axis=1
                        )

                        # Save updated DataFrame
                        st.session_state.uploaded_file = new_df
                        st.success("✅ One-Hot Encoding applied successfully!")
                        st.dataframe(new_df, use_container_width=True)
                        st.session_state.cleaned_data = st.session_state.uploaded_file
                        # Download option
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")

                    else:
                        st.warning("⚠️ Please select at least one column to encode.")
    else:
        st.warning("⚠️ Please upload a CSV file first to use encoding options.")

elif data_processing_options == "Missing Value Handling":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #6c63ff;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
💡 <b>Tip:</b> Use this tool to handle missing values in your dataset effectively.
    </div>
    """, unsafe_allow_html=True)

    # Check for uploaded data
    if st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()
        st.markdown("<h4>📊 Here is your data:</h4>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

        missing_value_option = st.radio("Choose Missing Value Handling Method", ("Drop Rows", "Fill 0 for Numeric", "Fill Mean For Numeric", "Fill Median for Numeric", "Fill Mode For Categorical", "Custom Fill Value"))
        if missing_value_option == "Drop Rows":
            if st.button("Apply Drop Rows"):
                df_dropped = df.dropna()
                st.session_state.uploaded_file = df_dropped
                st.success("✅ Rows with missing values dropped successfully!")
                st.dataframe(df_dropped, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")


        elif missing_value_option == "Fill 0 for Numeric":
            if st.button("Apply Fill 0"):
                df_filled = df.fillna(0)
                st.session_state.uploaded_file = df_filled
                st.success("✅ Missing values filled with 0 successfully!")
                st.dataframe(df_filled, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
        elif missing_value_option == "Fill Mean For Numeric":
            options = df.select_dtypes(include=['number']).columns.tolist()
            if st.button("Apply Fill Mean"):
                df_filled = df.fillna(df[options].mean())
                st.session_state.uploaded_file = df_filled
                st.success("✅ Missing values filled with mean successfully!")
                st.dataframe(df_filled, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
        elif missing_value_option == "Fill Median for Numeric":
            options = df.select_dtypes(include=['number']).columns.tolist()
            if st.button("Apply Fill Median"):
                df_filled = df.fillna(df[options].median())
                st.session_state.uploaded_file = df_filled
                st.success("✅ Missing values filled with median successfully!")
                st.dataframe(df_filled, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
        elif missing_value_option == "Fill Mode For Categorical":
            if st.button("Apply Fill Mode"):
                for col in df.select_dtypes(include=['object', 'category']).columns:
                    df[col].fillna(df[col].mode()[0], inplace=True)
                st.session_state.uploaded_file = df
                st.success("✅ Missing values filled with mode successfully!")
                st.dataframe(df, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
        elif missing_value_option == "Custom Fill Value":
            custom_value = st.text_input("Enter Custom Fill Value")
            if st.button("Apply Custom Fill"):
                df_filled = df.fillna(custom_value)
                st.session_state.uploaded_file = df_filled
                st.success("✅ Missing values filled with custom value successfully!")
                st.dataframe(df_filled, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
    else:
        st.warning("⚠️ Please upload a CSV file first to use missing value handling options.")
elif data_processing_options == "Feature Scaling / Normalization":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #6c63ff;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
💡 <b>Tip:</b> Use this tool Which acts as a feature scaling and normalization technique in your dataset effectively.
    </div>
    """, unsafe_allow_html=True)
    # Check for uploaded data
    if st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()
        st.markdown("<h4>📊 Here is your data:</h4>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)
        # Select numeric columns safely
        num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

        if len(num_cols) == 0:
            st.warning("⚠️ No numeric columns found for scaling.")
        else:
            st.write("### Numeric Columns Found:", num_cols)

            scaling_option = st.radio(
                "Choose Scaling Technique:",
                ("StandardScaler (Z-score Normalization)", "MinMaxScaler (0-1 Normalization)")
            )

            if st.button("⚙️ Apply Scaling"):
                try:
                    # Choose the appropriate scaler
                    if scaling_option == "StandardScaler (Z-score Normalization)":
                        scaler = StandardScaler()
                    else:
                        scaler = MinMaxScaler()

                    # Apply scaling only to numeric columns
                    df[num_cols] = scaler.fit_transform(df[num_cols])

                    st.session_state.uploaded_file = df
                    st.success(f"✅ {scaling_option} applied successfully!")
                    st.dataframe(df, use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # Allow download
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Scaled CSV", csv, "scaled_data.csv", "text/csv")

                except Exception as e:
                    st.error(f"⚠️ Error while scaling: {e}")
    else:
        st.warning("⚠️ Please upload a CSV file first.")
elif data_processing_options=="Duplicate Handling":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #6c63ff;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
💡 <b>Tip:</b> Use this tool for handeling duplicates in your dataset effectively.
    </div>
    """, unsafe_allow_html=True)
    # Check for uploaded data
    if st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()
        st.markdown("<h4>📊 Here is your data:</h4>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)
        explode_column = st.selectbox("Select column to explode", df.columns)
        separator = st.text_input("Enter the separator (default is comma):", value=",")

        if st.button("Apply Explode"):
            try:
                # ✅ Ensure column exists and is a Series
                if explode_column not in df.columns:
                    st.error("❌ Column not found.")
                else:
                    # Convert column to string before splitting
                    df[explode_column] = df[explode_column].astype(str).str.split(separator)

                    # Explode into multiple rows
                    df = df.explode(explode_column)

                    # Clean spaces and drop empty values
                    df[explode_column] = df[explode_column].str.strip()
                    df = df[df[explode_column] != ""]

                    # Save new version
                    st.session_state.uploaded_file = df
                    st.success(f"✅ Column '{explode_column}' exploded successfully!")
                    st.dataframe(df, use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # Download option
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")

            except Exception as e:
                st.error(f"⚠️ Error while exploding column: {e}")
    else:
        st.warning("⚠️ Please upload a CSV file first.")
elif data_processing_options == "Outlier Detection & Removal":
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy import stats

    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #ff4757;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
    💡 <b>Tip:</b> Detect and visualize outliers using Boxplots or Scatterplots. Then remove them or download a cleaned dataset.
    </div>
    """, unsafe_allow_html=True)

    if "uploaded_file" in st.session_state and st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()
        num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

        if len(num_cols) == 0:
            st.warning("⚠️ No numeric columns found for outlier detection.")
        else:
            selected_col = st.selectbox("Select a column to analyze for outliers", num_cols)
            method = st.radio("Choose Detection Method", ("IQR", "Z-Score"))
            chart_type = st.radio("Choose Visualization Type", ("Boxplot", "Scatterplot"))

            if st.button("🔍 Detect Outliers"):
                if selected_col:
                    data = df[selected_col].dropna()

                    # --- IQR Method ---
                    if method == "IQR":
                        Q1 = data.quantile(0.25)
                        Q3 = data.quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        outliers = df[(df[selected_col] < lower_bound) | (df[selected_col] > upper_bound)]
                        st.info(f"🔎 Found {len(outliers)} outliers using IQR method.")

                    # --- Z-Score Method ---
                    elif method == "Z-Score":
                        z_scores = np.abs(stats.zscore(data))
                        outliers = df[z_scores > 3]
                        st.info(f"🔎 Found {len(outliers)} outliers using Z-Score method.")

                    # ✅ Save detected outliers in session_state
                    st.session_state["outliers_detected"] = outliers
                    st.session_state["last_selected_col"] = selected_col

                    # --- Visualization ---
                    fig, ax = plt.subplots(figsize=(8, 4))
                    plt.style.use('seaborn-v0_8-whitegrid')

                    if chart_type == "Boxplot":
                        ax.boxplot(data, vert=False, patch_artist=True,
                                   boxprops=dict(facecolor="#00bcd4", alpha=0.6),
                                   medianprops=dict(color='black'),
                                   flierprops=dict(markerfacecolor='red', marker='o', markersize=6))
                        ax.set_title(f"📊 Boxplot of {selected_col}")
                        ax.set_xlabel(selected_col)

                    elif chart_type == "Scatterplot":
                        ax.scatter(range(len(data)), data, color="#00bcd4", alpha=0.6, label='Normal Data')
                        if not outliers.empty:
                            ax.scatter(outliers.index, outliers[selected_col],
                                       color='red', label='Outliers', alpha=0.8)
                        ax.legend()
                        ax.set_title(f"📈 Scatterplot of {selected_col} (Outliers Highlighted)")

                    st.pyplot(fig)

            # ✅ Show cleaning section AFTER detection
            if "outliers_detected" in st.session_state and not st.session_state["outliers_detected"].empty:
                outliers = st.session_state["outliers_detected"]
                selected_col = st.session_state["last_selected_col"]

                st.markdown(f"<h4 style='color:#ff4757;'>🧹 {len(outliers)} outliers found in '{selected_col}'</h4>", unsafe_allow_html=True)

                cleaning_method = st.radio("Choose Cleaning Method:", ("Remove Outliers", "Cap Outliers (Winsorize)"))

                if st.button("🧹 Clean Outliers"):
                    df_cleaned = df.copy()

                    if cleaning_method == "Remove Outliers":
                        df_cleaned = df_cleaned[~df_cleaned.index.isin(outliers.index)]
                        st.success("✅ Outliers removed successfully!")

                    elif cleaning_method == "Cap Outliers (Winsorize)":
                        Q1 = df_cleaned[selected_col].quantile(0.25)
                        Q3 = df_cleaned[selected_col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        df_cleaned[selected_col] = np.clip(df_cleaned[selected_col], lower_bound, upper_bound)
                        st.success("✅ Outliers capped (Winsorized) successfully!")

                    # Save updated data
                    st.session_state.uploaded_file = df_cleaned

                    # --- Before vs After Comparison ---
                    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                    plt.style.use('seaborn-v0_8-whitegrid')

                    axes[0].boxplot(df[selected_col], vert=False, patch_artist=True,
                                    boxprops=dict(facecolor='#ff7f50', alpha=0.6))
                    axes[0].set_title('Before Cleaning')
                    axes[1].boxplot(df_cleaned[selected_col], vert=False, patch_artist=True,
                                    boxprops=dict(facecolor='#00bcd4', alpha=0.6))
                    axes[1].set_title('After Cleaning')

                    st.pyplot(fig)
                    st.dataframe(df_cleaned.head())
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # Download option
                    csv = df_cleaned.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download Cleaned Data",
                        csv,
                        "cleaned_outliers.csv",
                        "text/csv"
                    )
    else:
        st.warning("⚠️ Please upload a dataset first.")

elif data_processing_options == "Feature Transformation":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #00c6ff;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
    💡 <b>Tip:</b> Feature transformations help improve model accuracy by reshaping data distributions and relationships.
    </div>
    """, unsafe_allow_html=True)

    if "uploaded_file" in st.session_state and st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()
        st.dataframe(df.head())

        transform_type = st.selectbox(
            "Choose a Feature Transformation:",
            [
                "Log Transformation",
                "Square Root Transformation",
                "Box-Cox / Yeo-Johnson Transformation",
                "Polynomial Features",
                "Binning / Discretization",
                "Principal Component Analysis (PCA)"
            ]
        )

        num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

        if transform_type == "Log Transformation":
            selected_cols = st.multiselect("Select numeric columns for Log Transform", num_cols)
            if st.button("Apply Log Transform"):
                for col in selected_cols:
                    df[col + "_log"] = np.log1p(df[col])
                st.session_state.uploaded_file = df
                st.success("✅ Log Transformation applied successfully!")
                st.dataframe(df.head())
                st.session_state.cleaned_data = st.session_state.uploaded_file
        elif transform_type == "Square Root Transformation":
            selected_cols = st.multiselect("Select columns for Square Root Transform", num_cols)
            if st.button("Apply √ Transform"):
                for col in selected_cols:
                    df[col + "_sqrt"] = np.sqrt(df[col].clip(lower=0))
                st.session_state.uploaded_file = df
                st.success("✅ Square Root Transformation applied successfully!")
                st.dataframe(df.head())
                st.session_state.cleaned_data = st.session_state.uploaded_file
        elif transform_type == "Box-Cox / Yeo-Johnson Transformation":
            from sklearn.preprocessing import PowerTransformer
            method = st.radio("Choose method:", ("Box-Cox", "Yeo-Johnson"))
            selected_cols = st.multiselect("Select numeric columns", num_cols)
            if st.button("Apply Power Transform"):
                scaler = PowerTransformer(method='yeo-johnson' if method == "Yeo-Johnson" else 'box-cox')
                df[selected_cols] = scaler.fit_transform(df[selected_cols])
                st.session_state.uploaded_file = df
                st.success(f"✅ {method} Power Transformation applied!")
                st.dataframe(df.head())
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")

        elif transform_type == "Polynomial Features":
            from sklearn.preprocessing import PolynomialFeatures
            degree = st.slider("Select degree", 2, 5, 2)
            selected_cols = st.multiselect("Select numeric columns", num_cols)
            if st.button("Apply Polynomial Features"):
                poly = PolynomialFeatures(degree=degree, include_bias=False)
                poly_df = pd.DataFrame(
                    poly.fit_transform(df[selected_cols]),
                    columns=poly.get_feature_names_out(selected_cols)
                )
                df = pd.concat([df.drop(columns=selected_cols), poly_df], axis=1)
                st.session_state.uploaded_file = df
                st.success("✅ Polynomial Features added successfully!")
                st.dataframe(df.head())
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")

        elif transform_type == "Binning / Discretization":
            selected_col = st.selectbox("Select a numeric column to bin", num_cols)
            bins = st.slider("Number of bins", 2, 10, 4)
            if st.button("Apply Binning"):
                df[selected_col + "_binned"] = pd.cut(df[selected_col], bins=bins, labels=False)
                st.session_state.uploaded_file = df
                st.success(f"✅ {bins}-bin discretization applied to {selected_col}!")
                st.dataframe(df.head())
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")

        elif transform_type == "Principal Component Analysis (PCA)":
            from sklearn.decomposition import PCA
            n_comp = st.slider("Select number of components", 1, min(len(num_cols), 5), 2)
            if st.button("Apply PCA"):
                pca = PCA(n_components=n_comp)
                pca_data = pca.fit_transform(df[num_cols])
                pca_df = pd.DataFrame(pca_data, columns=[f"PCA_{i+1}" for i in range(n_comp)])
                df = pd.concat([df.reset_index(drop=True), pca_df], axis=1)
                st.session_state.uploaded_file = df
                st.success(f"✅ PCA applied with {n_comp} components!")
                st.dataframe(df.head())
                st.session_state.cleaned_data = st.session_state.uploaded_file
                # Download option
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")

    else:
        st.warning("⚠️ Please upload a CSV file first.")
elif data_processing_options == "Column Operations":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #009688;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
    💡 <b>Tip:</b> Perform common column operations like drop, add, merge, or split — instantly.
    </div>
    """, unsafe_allow_html=True)

    if "uploaded_file" in st.session_state and st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()

        column_operation = st.selectbox(
            "Select Column Operation",
            ["Drop Column", "Add New Column", "Concatenate Columns", "Split Column"]
        )

        # 🧹 1️⃣ DROP COLUMNS
        if column_operation == "Drop Column":
            col_to_drop = st.multiselect("Select Columns to Drop", df.columns.tolist())
            if st.button("Apply Drop"):
                if col_to_drop:
                    st.session_state.previous_df = df.copy()  # for undo
                    df.drop(columns=col_to_drop, inplace=True)
                    st.session_state.uploaded_file = df
                    st.success(f"✅ Columns {col_to_drop} dropped successfully!")
                    st.dataframe(df.head(), use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
                else:
                    st.warning("⚠️ Please select at least one column to drop.")

        # ➕ 2️⃣ ADD NEW COLUMN
        elif column_operation == "Add New Column":
            new_col_name = st.text_input("Enter New Column Name", "")
            new_col_value = st.text_input("Enter Default Value for New Column", "")
            if st.button("Add Column"):
                if new_col_name:
                    if new_col_name in df.columns:
                        st.warning(f"⚠️ Column '{new_col_name}' already exists.")
                    else:
                        st.session_state.previous_df = df.copy()
                        df[new_col_name] = new_col_value
                        st.session_state.uploaded_file = df
                        st.success(f"✅ Column '{new_col_name}' added successfully!")
                        st.dataframe(df.head(), use_container_width=True)
                        st.session_state.cleaned_data = st.session_state.uploaded_file
                        # Download option
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
                else:
                    st.error("❌ Please enter a valid column name.")

        # 🔗 3️⃣ CONCATENATE COLUMNS
        elif column_operation == "Concatenate Columns":
            cols_to_concat = st.multiselect("Select Columns to Concatenate", df.columns.tolist())
            new_col_name = st.text_input("Enter New Column Name for Concatenated Result", "")
            separator = st.text_input("Enter Separator (default is space)", " ")

            if st.button("Concatenate"):
                if len(cols_to_concat) >= 2 and new_col_name:
                    st.session_state.previous_df = df.copy()
                    df[cols_to_concat] = df[cols_to_concat].fillna('')
                    df[new_col_name] = df[cols_to_concat].astype(str).agg(separator.join, axis=1)
                    st.session_state.uploaded_file = df
                    st.success(f"✅ Columns concatenated into '{new_col_name}' successfully!")
                    st.dataframe(st.session_state.uploaded_file, use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # Download option
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
                else:
                    st.error("❌ Please select at least two columns and provide a new column name.")

        # ✂️ 4️⃣ SPLIT COLUMN
        elif column_operation == "Split Column":
            col_to_split = st.selectbox("Select Column to Split", df.columns.tolist())
            separator = st.text_input("Enter Separator (default is space)", " ")
            new_col_names = st.text_input("Enter New Column Names (comma-separated)", "")

            if st.button("Split Column"):
                if col_to_split and new_col_names:
                    new_col_names_list = [name.strip() for name in new_col_names.split(",")]
                    split_data = df[col_to_split].astype(str).str.split(separator, expand=True)
                    n_splits = split_data.shape[1]

                    # Adjust if names mismatch
                    if n_splits != len(new_col_names_list):
                        st.warning(f"⚠️ Detected {n_splits} parts but you provided {len(new_col_names_list)} names. Auto-renaming applied.")
                        new_col_names_list = [f"{col_to_split}_part{i+1}" for i in range(n_splits)]

                    st.session_state.previous_df = df.copy()
                    for i, new_name in enumerate(new_col_names_list):
                        df[new_name] = split_data[i]

                    st.session_state.uploaded_file = df
                    st.success(f"✅ Column '{col_to_split}' split into {len(new_col_names_list)} columns successfully!")
                    st.dataframe(df.head(), use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # Download option
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("⬇️ Download Processed CSV", csv, "exploded_data.csv", "text/csv")
                else:
                    st.error("❌ Please select a column and provide new column names.")

        # 🔙 Optional Undo Feature
        if "previous_df" in st.session_state:
            if st.button("↩️ Undo Last Operation"):
                st.session_state.uploaded_file = st.session_state.previous_df
                st.success("✅ Reverted last change successfully!")
                st.dataframe(st.session_state.uploaded_file, use_container_width=True)
                st.session_state.cleaned_data = st.session_state.uploaded_file

    else:
        st.warning("⚠️ Please upload a dataset first.")
elif data_processing_options == "Date/Time Processing":
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #6a1b9a;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
    💡 <b>Tip:</b> Convert, extract, and reformat your date columns with ease — ideal for time-based analysis!
    </div>
    """, unsafe_allow_html=True)

    # ✅ Check if dataset exists
    if "uploaded_file" in st.session_state and st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()

        # Detect potential date columns
        date_cols = [col for col in df.columns if "date" in col.lower()]
        if not date_cols:
            date_cols = df.select_dtypes(include=["object"]).columns.tolist()

        selected_col = st.selectbox("📅 Select a Date Column", date_cols)

        # User action: choose between feature extraction and reformatting
        date_action = st.radio(
            "Choose an Action",
            ["Extract Date Components", "Convert Date Format"]
        )

        # -----------------------
        # 🧠 OPTION 1: EXTRACT DATE COMPONENTS
        # -----------------------
        if date_action == "Extract Date Components":
            if st.button("📆 Extract Date Components"):
                try:
                    # Convert safely
                    df[selected_col] = pd.to_datetime(df[selected_col], errors="coerce")

                    if df[selected_col].isna().all():
                        st.error("❌ Could not parse any valid datetime values in this column.")
                    else:
                        # Extract components
                        df[selected_col + "_year"] = df[selected_col].dt.year
                        df[selected_col + "_month"] = df[selected_col].dt.month
                        df[selected_col + "_day"] = df[selected_col].dt.day
                        df[selected_col + "_weekday"] = df[selected_col].dt.day_name()
                        df[selected_col + "_weeknum"] = df[selected_col].dt.isocalendar().week

                        # Update state and display
                        st.session_state.uploaded_file = df
                        st.success(f"✅ Extracted date features from '{selected_col}' successfully!")
                        st.dataframe(df.head(), use_container_width=True)
                        st.session_state.cleaned_data = st.session_state.uploaded_file
                        # Download button
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "⬇️ Download Date-Processed CSV",
                            csv,
                            "date_processed.csv",
                            "text/csv"
                        )
                except Exception as e:
                    st.error(f"⚠️ Error: {e}")

        # -----------------------
        # 🧩 OPTION 2: CONVERT DATE FORMAT
        # -----------------------
        elif date_action == "Convert Date Format":
            format_option = st.selectbox(
                "Select Desired Date Format",
                [
                    "DD/MM/YYYY",
                    "MM/DD/YYYY",
                    "YYYY/MM/DD",
                    "DD-MM-YYYY",
                    "MM-DD-YYYY",
                    "YYYY-MM-DD"
                ]
            )

            if st.button("🔄 Convert Date Format"):
                try:
                    # Try parsing with dayfirst=True for flexibility
                    df[selected_col] = pd.to_datetime(df[selected_col], dayfirst=True, errors='coerce')

                    if df[selected_col].isna().all():
                        st.error("❌ Could not parse any valid datetime values in this column.")
                    else:
                        format_map = {
                            "DD/MM/YYYY": "%d/%m/%Y",
                            "MM/DD/YYYY": "%m/%d/%Y",
                            "YYYY/MM/DD": "%Y/%m/%d",
                            "DD-MM-YYYY": "%d-%m-%Y",
                            "MM-DD-YYYY": "%m-%d-%Y",
                            "YYYY-MM-DD": "%Y-%m-%d"
                        }

                        chosen_format = format_map[format_option]

                        df[selected_col + "_formatted"] = df[selected_col].dt.strftime(chosen_format)
                        st.session_state.uploaded_file = df

                        st.success(f"✅ Converted '{selected_col}' to {format_option} successfully!")
                        st.dataframe(df[[selected_col, selected_col + '_formatted']].head(), use_container_width=True)
                        st.session_state.cleaned_data = st.session_state.uploaded_file
                        # Download option
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "⬇️ Download Reformatted CSV",
                            csv,
                            "date_format_converted.csv",
                            "text/csv"
                        )

                except Exception as e:
                    st.error(f"⚠️ Error while converting dates: {e}")

    else:
        st.warning("⚠️ Please upload a dataset first.")
elif data_processing_options == "Data Type Conversion":
    # 💡 Header / Info box
    st.markdown("""
    <div style='
        background-color: #f9f9f9;
        border-left: 5px solid #6a1b9a;
        padding: 15px;
        border-radius: 8px;
        font-family: "Segoe UI", sans-serif;
        color: #333333;
        font-size: 16px;
    '>
    💡 <b>Tip:</b> Easily convert columns between data types — Integer, Float, String, or Boolean.
    </div>
    """, unsafe_allow_html=True)

    # ✅ Ensure dataset is uploaded
    if "uploaded_file" in st.session_state and st.session_state.uploaded_file is not None:
        df = st.session_state.uploaded_file.copy()

        # Step 1️⃣: Select columns to convert
        selected_cols = st.multiselect("📂 Select column(s) to convert their data type", df.columns)

        # Step 2️⃣: Choose desired type
        selected_dtype = st.selectbox(
            "🎯 Select the data type to convert to",
            ("Integer", "Float", "String", "Boolean")
        )

        # Step 3️⃣: Apply conversion
        if st.button("🔄 Convert Data Type"):
            try:
                if not selected_cols:
                    st.warning("⚠️ Please select at least one column.")
                else:
                    for col in selected_cols:
                        # Integer Conversion
                        if selected_dtype == "Integer":
                            df[col] = pd.to_numeric(df[col], errors='coerce')
                            df[col].replace([np.inf, -np.inf], np.nan, inplace=True)
                            df[col].fillna(0, inplace=True)
                            df[col] = df[col].astype(int)

                        # Float Conversion
                        elif selected_dtype == "Float":
                            df[col] = pd.to_numeric(df[col], errors='coerce')
                            df[col].replace([np.inf, -np.inf], np.nan, inplace=True)
                            df[col] = df[col].astype(float)

                        # String Conversion
                        elif selected_dtype == "String":
                            df[col] = df[col].astype(str)

                        # Boolean Conversion
                        elif selected_dtype == "Boolean":
                            df[col] = (
                                df[col].astype(str).str.lower().map({
                                    'true': True, 'false': False,
                                    '1': True, '0': False
                                }).fillna(False).astype(bool)
                            )

                    # ✅ Save updated DataFrame
                    st.session_state.uploaded_file = df
                    st.success(f"✅ Successfully converted {selected_cols} to {selected_dtype}!")
                    st.dataframe(df.head(), use_container_width=True)
                    st.session_state.cleaned_data = st.session_state.uploaded_file
                    # ✅ Download Button
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "⬇️ Download Converted CSV",
                        csv,
                        "data_type_converted.csv",
                        "text/csv"
                    )

            except Exception as e:
                st.error(f"⚠️ Error while converting data types: {e}")

    else:
        st.warning("⚠️ Please upload a dataset first.")
st.markdown("""
<h1 style='
    text-align: center; 
    font-family: "Poppins", sans-serif; 
    font-size: 40px; 
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
'>
🧠 SQL Work Space.
</h1>
""", unsafe_allow_html=True)
# ✅ Step 1: Initialize SQLite connection first
if "conn" not in st.session_state:
  st.session_state.conn = sqlite3.connect("datavision_workspace.db", check_same_thread=False)

conn = st.session_state.conn
cursor = conn.cursor()

# ✅ Step 2: Upload and load CSV/Excel into SQL
st.markdown("### 📤 Upload a Dataset to Load into Database")
uploaded_file = st.file_uploader("Upload CSV or Excel File", type=['csv', 'xlsx'])

if uploaded_file:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        table_name = st.text_input("Enter a table name:", "uploaded_table")

        if st.button("📥 Load Data Into Database"):
            df.to_sql(table_name, conn, if_exists="replace", index=False)
            st.success(f"✅ '{table_name}' loaded successfully into the SQL workspace!")
            st.session_state.last_table = table_name

    except Exception as e:
        st.error(f"❌ Error while loading file: {e}")

# ✅ Step 3: SQL Query Editor
st.markdown("### 🧠 SQL Query Editor")
sql_query = st.text_area(
    "Type your SQL query below (supports ALL SQL commands):",
    placeholder="Example: SELECT * FROM uploaded_table LIMIT 10;"
)

if st.button("▶️ Execute SQL Query"):
    try:
        cursor.execute(sql_query)
        conn.commit()

        # Try fetching SELECT results
        try:
            result = pd.read_sql_query(sql_query, conn)
            if not result.empty:
                st.success("✅ Query executed successfully!")
                st.dataframe(result, use_container_width=True)
                st.session_state.cleaned_data = result
                # Download query result
                csv = result.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "⬇️ Download Query Result as CSV",
                    csv,
                    "query_result.csv",
                    "text/csv"
                )
            else:
                st.info("✅ Query executed successfully (no rows returned).")
        except Exception:
            st.info("✅ Non-SELECT query executed successfully.")

    except Exception as e:
        st.error(f"❌ SQL Error: {e}")

# ✅ Step 4: View Tables and Schema
with st.expander("📋 View Database Tables and Schema"):
    try:
        tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
        if not tables.empty:
            for t in tables["name"]:
                st.markdown(f"#### 📄 Table: `{t}`")
                schema = pd.read_sql_query(f"PRAGMA table_info({t});", conn)
                st.dataframe(schema)
        else:
            st.info("No tables found in database.")
    except Exception as e:
        st.error(f"Error retrieving schema: {e}")

# ✅ Step 5: Export Database
with st.expander("💾 Export or Backup Database"):
    try:
        db_buffer = io.BytesIO()
        with open("datavision_workspace.db", "rb") as f:
            db_buffer.write(f.read())
        st.download_button(
            "⬇️ Download SQLite Database (.db)",
            db_buffer.getvalue(),
            "datavision_workspace.db",
            "application/x-sqlite3"
        )
    except Exception as e:
        st.error(f"Error exporting database: {e}")
#switch to visualization page
if st.button("Go to Visualization Page ▶️"):
    if st.session_state.uploaded_file is not None:
        st.switch_page("pages/visualization.py")
    else:
        st.warning("please upload a csv file to proceed!")