
import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder

import sys

print("Python version:", sys.version)

try:
    import joblib
    print("Joblib version:", joblib.__version__)
except ImportError as e:
    print("Joblib import failed:", e)


# =========================================================
# 1. Page Configuration
# =========================================================

st.set_page_config(
    page_title="SuperKart Sales Prediction",
    page_icon="🛒",
    layout="wide"
)


# =========================================================
# 2. Paths
# =========================================================

MODEL_PATH = "SuperKart_project/deployment/SuperKart_model.pkl"
DATA_PATH = "SuperKart_project/data/SuperKart.csv"
XTRAIN_PATH = "SuperKart_project/data/Xtrain.csv"


# =========================================================
# 3. Load Model
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =========================================================
# 4. Load Dataset
# =========================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    # Fix data inconsistency exactly as in prep.py
    df['Product_Sugar_Content'] = df[
        'Product_Sugar_Content'
    ].replace({
        'reg': 'Regular',
        'REG': 'Regular',
        'regular': 'Regular',
        'Low sugar': 'Low Sugar',
        'low sugar': 'Low Sugar',
        'No sugar': 'No Sugar',
        'no sugar': 'No Sugar'
    })

    # Feature engineering
    df['Product_Category_Code'] = (
        df['Product_Id'].str[:2]
    )

    return df


try:

    df = load_data()

except Exception as e:

    st.error(
        f"Unable to load dataset: {e}"
    )

    st.info(
        "Please ensure SuperKart.csv exists in the data folder."
    )

    st.stop()


# =========================================================
# 5. Load Training Feature Columns
# =========================================================

@st.cache_data
def load_feature_columns():

    X_train = pd.read_csv(XTRAIN_PATH)

    return X_train.columns.tolist()


try:

    FEATURE_COLUMNS = load_feature_columns()

except Exception as e:

    st.error(
        f"Unable to load training feature columns: {e}"
    )

    st.stop()


# =========================================================
# 6. Encoding
# =========================================================

@st.cache_data
def create_encoding_maps(df):

    encoding_maps = {}

    categorical_columns = [
        'Product_Id',
        'Product_Sugar_Content',
        'Product_Type',
        'Store_Id',
        'Store_Size',
        'Store_Location_City_Type',
        'Store_Type',
        'Product_Category_Code'
    ]

    for col in categorical_columns:

        le = LabelEncoder()

        le.fit(
            df[col].astype(str)
        )

        encoding_maps[col] = {
            value: int(code)
            for value, code in zip(
                le.classes_,
                le.transform(le.classes_)
            )
        }

    return encoding_maps


ENCODING_MAPS = create_encoding_maps(df)


# =========================================================
# 7. Header
# =========================================================

st.title("🛒 SuperKart Sales Prediction")

st.write(
    """
    Enter product and store details below to predict
    the estimated sales for the selected product.
    """
)

st.divider()


# =========================================================
# 8. Input Form
# =========================================================

with st.form("superkart_prediction_form"):

    st.subheader("📦 Product Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        product_id = st.selectbox(
            "Product ID",
            sorted(df['Product_Id'].unique())
        )

        product_weight = st.number_input(
            "Product Weight",
            min_value=0.0,
            value=float(df['Product_Weight'].median()),
            step=0.1
        )

        sugar_content = st.selectbox(
            "Product Sugar Content",
            sorted(df['Product_Sugar_Content'].unique())
        )

    with col2:

        product_area = st.number_input(
            "Product Allocated Area",
            min_value=0.0,
            max_value=1.0,
            value=float(df['Product_Allocated_Area'].median()),
            step=0.01,
            format="%.3f"
        )

        product_type = st.selectbox(
            "Product Type",
            sorted(df['Product_Type'].unique())
        )

        product_mrp = st.number_input(
            "Product MRP",
            min_value=0.0,
            value=float(df['Product_MRP'].median()),
            step=1.0
        )

    with col3:

        product_category_code = product_id[:2]

        st.text_input(
            "Product Category Code",
            value=product_category_code,
            disabled=True
        )


    # -----------------------------------------------------
    # Store Information
    # -----------------------------------------------------

    st.subheader("🏪 Store Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        store_id = st.selectbox(
            "Store ID",
            sorted(df['Store_Id'].unique())
        )

        store_size = st.selectbox(
            "Store Size",
            sorted(df['Store_Size'].dropna().unique())
        )

    with col2:

        store_location = st.selectbox(
            "Store Location City Type",
            sorted(
                df['Store_Location_City_Type'].unique()
            )
        )

        store_type = st.selectbox(
            "Store Type",
            sorted(df['Store_Type'].unique())
        )

    with col3:

        establishment_year = st.selectbox(
            "Store Establishment Year",
            sorted(
                df['Store_Establishment_Year'].unique()
            )
        )

        store_age = 2026 - int(establishment_year)

        st.metric(
            "Store Age",
            f"{store_age} years"
        )


    # -----------------------------------------------------
    # Prediction Button
    # -----------------------------------------------------

    submitted = st.form_submit_button(
        "🔮 Predict Sales",
        use_container_width=True
    )


# =========================================================
# 9. Prediction
# =========================================================

if submitted:

    try:

        # -------------------------------------------------
        # Encode categorical inputs
        # -------------------------------------------------

        product_id_encoded = ENCODING_MAPS[
            'Product_Id'
        ][product_id]

        sugar_encoded = ENCODING_MAPS[
            'Product_Sugar_Content'
        ][sugar_content]

        product_type_encoded = ENCODING_MAPS[
            'Product_Type'
        ][product_type]

        store_id_encoded = ENCODING_MAPS[
            'Store_Id'
        ][store_id]

        store_size_encoded = ENCODING_MAPS[
            'Store_Size'
        ][store_size]

        store_location_encoded = ENCODING_MAPS[
            'Store_Location_City_Type'
        ][store_location]

        store_type_encoded = ENCODING_MAPS[
            'Store_Type'
        ][store_type]

        product_category_encoded = ENCODING_MAPS[
            'Product_Category_Code'
        ][product_category_code]


        # -------------------------------------------------
        # Create Input DataFrame
        # -------------------------------------------------

        input_data = pd.DataFrame({

            "Product_Id": [
                product_id_encoded
            ],

            "Product_Weight": [
                product_weight
            ],

            "Product_Sugar_Content": [
                sugar_encoded
            ],

            "Product_Allocated_Area": [
                product_area
            ],

            "Product_Type": [
                product_type_encoded
            ],

            "Product_MRP": [
                product_mrp
            ],

            "Store_Id": [
                store_id_encoded
            ],

            "Store_Size": [
                store_size_encoded
            ],

            "Store_Location_City_Type": [
                store_location_encoded
            ],

            "Store_Type": [
                store_type_encoded
            ],

            "Store_Age": [
                store_age
            ],

            "Product_Category_Code": [
                product_category_encoded
            ]
        })


        # -------------------------------------------------
        # Force exact training feature order
        # -------------------------------------------------

        input_data = input_data[
            FEATURE_COLUMNS
        ]


        # -------------------------------------------------
        # Predict
        # -------------------------------------------------

        prediction = model.predict(
            input_data
        )[0]


        # -------------------------------------------------
        # Display Prediction
        # -------------------------------------------------

        st.divider()

        st.subheader("🎯 Sales Prediction Result")

        st.success(
            "Sales prediction completed successfully!"
        )

        st.metric(
            label="Predicted Product Sales",
            value=f"{prediction:,.2f}"
        )


        # -------------------------------------------------
        # Display Input Data
        # -------------------------------------------------

        with st.expander(
            "🔍 View Encoded Model Input"
        ):

            st.dataframe(
                input_data,
                use_container_width=True
            )


        # -------------------------------------------------
        # Display Human-readable Input
        # -------------------------------------------------

        with st.expander(
            "📋 View Product & Store Details"
        ):

            display_data = pd.DataFrame({

                "Feature": [
                    "Product ID",
                    "Product Weight",
                    "Sugar Content",
                    "Allocated Area",
                    "Product Type",
                    "Product MRP",
                    "Store ID",
                    "Store Size",
                    "Store Location",
                    "Store Type",
                    "Store Establishment Year",
                    "Store Age",
                    "Product Category"
                ],

                "Value": [
                    product_id,
                    product_weight,
                    sugar_content,
                    product_area,
                    product_type,
                    product_mrp,
                    store_id,
                    store_size,
                    store_location,
                    store_type,
                    establishment_year,
                    store_age,
                    product_category_code
                ]
            })

            st.dataframe(
                display_data,
                use_container_width=True,
                hide_index=True
            )


    except Exception as e:

        st.error(
            f"Prediction failed: {e}"
        )
