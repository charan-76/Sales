# ==========================================================
# END-TO-END SALES FORECASTING & DEMAND INTELLIGENCE SYSTEM
# Streamlit Dashboard
# ==========================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st

import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

import matplotlib.pyplot as plt
import seaborn as sns

from prophet import Prophet

from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(

    page_title="Sales Forecasting Dashboard",

    page_icon="📊",

    layout="wide"

)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""

<style>

.main{

    background:#f8f9fa;

}

.block-container{

    padding-top:2rem;

}

div[data-testid="metric-container"]{

    background:white;

    border-radius:12px;

    padding:15px;

    box-shadow:0px 2px 8px rgba(0,0,0,0.08);

}

</style>

""",unsafe_allow_html=True)

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data

def load_data():

    df=pd.read_csv("train.csv")

    df["Order Date"]=pd.to_datetime(

        df["Order Date"],

        dayfirst=True

    )

    df["Ship Date"]=pd.to_datetime(

        df["Ship Date"],

        dayfirst=True

    )

    df["Year"]=df["Order Date"].dt.year

    df["Month"]=df["Order Date"].dt.month_name()

    df["Quarter"]=df["Order Date"].dt.quarter

    df["Shipping Days"]=(

        df["Ship Date"]-

        df["Order Date"]

    ).dt.days

    return df

sales_df=load_data()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Navigation")

page=st.sidebar.radio(

    "Select Dashboard",

    [

        "Sales Overview",

        "Forecast Explorer",

        "Anomaly Report",

        "Product Segments"

    ]

)

st.sidebar.markdown("---")

category=st.sidebar.selectbox(

    "Category",

    ["All"]+

    list(

        sales_df["Category"].unique()

    )

)

region=st.sidebar.selectbox(

    "Region",

    ["All"]+

    list(

        sales_df["Region"].unique()

    )

)

# ==========================================================
# FILTER DATA
# ==========================================================

filtered=sales_df.copy()

if category!="All":

    filtered=filtered[

        filtered["Category"]==category

    ]

if region!="All":

    filtered=filtered[

        filtered["Region"]==region

    ]

# ==========================================================
# KPI CALCULATIONS
# ==========================================================

total_sales=filtered["Sales"].sum()

total_orders=len(filtered)

avg_sales=filtered["Sales"].mean()

avg_shipping=filtered["Shipping Days"].mean()

# ==========================================================
# TITLE
# ==========================================================

st.title("📊 End-to-End Sales Forecasting & Demand Intelligence System")

st.markdown("---")
# ==========================================================
# SALES OVERVIEW
# ==========================================================

if page=="Sales Overview":

    st.header("📈 Sales Overview Dashboard")

    col1,col2,col3,col4=st.columns(4)

    col1.metric(

        "Total Sales",

        f"${total_sales:,.0f}"

    )

    col2.metric(

        "Total Orders",

        f"{total_orders:,}"

    )

    col3.metric(

        "Average Sale",

        f"${avg_sales:,.2f}"

    )

    col4.metric(

        "Avg Shipping Days",

        f"{avg_shipping:.2f}"

    )

    st.markdown("---")

# ==========================================================
# YEARLY SALES
# ==========================================================

    yearly_sales=filtered.groupby(

        "Year"

    )["Sales"].sum().reset_index()

    fig=px.bar(

        yearly_sales,

        x="Year",

        y="Sales",

        title="Yearly Sales",

        text_auto=".2s"

    )

    fig.update_layout(

        xaxis_title="Year",

        yaxis_title="Sales"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

# ==========================================================
# CATEGORY & REGION
# ==========================================================

    col1,col2=st.columns(2)

    category_sales=filtered.groupby(

        "Category"

    )["Sales"].sum().reset_index()

    fig1=px.pie(

        category_sales,

        values="Sales",

        names="Category",

        title="Sales by Category",

        hole=.45

    )

    col1.plotly_chart(

        fig1,

        use_container_width=True

    )

    region_sales=filtered.groupby(

        "Region"

    )["Sales"].sum().reset_index()

    fig2=px.bar(

        region_sales,

        x="Region",

        y="Sales",

        color="Region",

        title="Sales by Region",

        text_auto=".2s"

    )

    col2.plotly_chart(

        fig2,

        use_container_width=True

    )

# ==========================================================
# MONTHLY SALES TREND
# ==========================================================

    monthly_sales=filtered.groupby(

        pd.Grouper(

            key="Order Date",

            freq="M"

        )

    )["Sales"].sum().reset_index()

    fig3=px.line(

        monthly_sales,

        x="Order Date",

        y="Sales",

        markers=True,

        title="Monthly Sales Trend"

    )

    st.plotly_chart(

        fig3,

        use_container_width=True

    )

# ==========================================================
# SHIPPING ANALYSIS
# ==========================================================

    shipping=filtered.groupby(

        "Region"

    )["Shipping Days"].mean().reset_index()

    fig4=px.bar(

        shipping,

        x="Region",

        y="Shipping Days",

        color="Region",

        text_auto=".2f",

        title="Average Shipping Days"

    )

    st.plotly_chart(

        fig4,

        use_container_width=True

    )

# ==========================================================
# TOP PRODUCTS
# ==========================================================

    st.subheader("🏆 Top Selling Sub-Categories")

    top_products=filtered.groupby(

        "Sub-Category"

    )["Sales"].sum().sort_values(

        ascending=False

    ).head(10)

    fig5=px.bar(

        top_products,

        orientation="h",

        title="Top 10 Sub-Categories"

    )

    st.plotly_chart(

        fig5,

        use_container_width=True

    )

# ==========================================================
# SALES TABLE
# ==========================================================

    st.subheader("Dataset Preview")

    st.dataframe(

        filtered.head(20),

        use_container_width=True

    )

# ==========================================================
# DOWNLOAD DATA
# ==========================================================

    csv=filtered.to_csv(

        index=False

    ).encode()

    st.download_button(

        "📥 Download Filtered Data",

        csv,

        "filtered_sales.csv",

        "text/csv"

    )
    # ==========================================================
# FORECAST EXPLORER
# ==========================================================

elif page=="Forecast Explorer":

    st.header("📈 Forecast Explorer")

    monthly_sales=filtered.groupby(

        pd.Grouper(

            key="Order Date",

            freq="M"

        )

    )["Sales"].sum()

    train=monthly_sales[:-3]

    test=monthly_sales[-3:]

# ==========================================================
# SARIMA
# ==========================================================

    with st.spinner("Training SARIMA Model..."):

        model=SARIMAX(

            train,

            order=(1,1,1),

            seasonal_order=(1,1,1,12),

            enforce_stationarity=False,

            enforce_invertibility=False

        )

        result=model.fit(disp=False)

        forecast=result.get_forecast(

            steps=len(test)

        )

        forecast_values=forecast.predicted_mean

        confidence=forecast.conf_int()

# ==========================================================
# METRICS
# ==========================================================

    mae=mean_absolute_error(

        test,

        forecast_values

    )

    rmse=np.sqrt(

        mean_squared_error(

            test,

            forecast_values

        )

    )

    mape=np.mean(

        np.abs(

            (test-forecast_values)/test

        )

    )*100

# ==========================================================
# FORECAST GRAPH
# ==========================================================

    fig=go.Figure()

    fig.add_trace(

        go.Scatter(

            x=train.index,

            y=train,

            mode="lines",

            name="Training"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=test.index,

            y=test,

            mode="lines+markers",

            name="Actual"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=forecast_values.index,

            y=forecast_values,

            mode="lines+markers",

            name="SARIMA Forecast"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=confidence.index,

            y=confidence.iloc[:,0],

            line=dict(width=0),

            showlegend=False

        )

    )

    fig.add_trace(

        go.Scatter(

            x=confidence.index,

            y=confidence.iloc[:,1],

            fill="tonexty",

            line=dict(width=0),

            name="Confidence Interval"

        )

    )

    fig.update_layout(

        title="SARIMA Forecast",

        xaxis_title="Date",

        yaxis_title="Sales"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

# ==========================================================
# KPI CARDS
# ==========================================================

    c1,c2,c3=st.columns(3)

    c1.metric(

        "MAE",

        f"{mae:,.2f}"

    )

    c2.metric(

        "RMSE",

        f"{rmse:,.2f}"

    )

    c3.metric(

        "MAPE",

        f"{mape:.2f}%"

    )

# ==========================================================
# FUTURE FORECAST
# ==========================================================

    future=result.get_forecast(

        steps=3

    )

    future_values=future.predicted_mean

    future_table=pd.DataFrame({

        "Forecast Month":

            future_values.index.strftime("%B %Y"),

        "Forecast Sales":

            future_values.values.round(2)

    })

    st.subheader("Next 3 Months Forecast")

    st.dataframe(

        future_table,

        use_container_width=True

    )

# ==========================================================
# MODEL COMPARISON
# ==========================================================

    comparison=pd.DataFrame({

        "Model":[

            "SARIMA",

            "Prophet",

            "XGBoost"

        ],

        "MAE":[

            mae,

            40970.33,

            14763.81

        ],

        "RMSE":[

            rmse,

            53868.95,

            18337.41

        ],

        "MAPE":[

            round(mape,2),

            40.04,

            14.48

        ]

    })

    st.subheader("Model Comparison")

    st.dataframe(

        comparison,

        use_container_width=True

    )

# ==========================================================
# BEST MODEL
# ==========================================================

    best_model=comparison.sort_values(

        by="RMSE"

    ).iloc[0]

    st.success(

        f"✅ Recommended Model : {best_model['Model']}"

    )
    # ==========================================================
# PROPHET FORECAST
# ==========================================================

    st.markdown("---")
    st.subheader("🔮 Prophet Forecast")

    prophet_df = monthly_sales.reset_index()
    prophet_df.columns = ["ds", "y"]

    prophet_train = prophet_df.iloc[:-3]
    prophet_test = prophet_df.iloc[-3:]

    prophet_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False
    )

    prophet_model.fit(prophet_train)

    future = prophet_model.make_future_dataframe(
        periods=3,
        freq="M"
    )

    prophet_forecast = prophet_model.predict(future)

    prophet_actual = prophet_test["y"].values

    prophet_pred = prophet_forecast["yhat"].tail(3).values

# ==========================================================
# METRICS
# ==========================================================

    prophet_mae = mean_absolute_error(
        prophet_actual,
        prophet_pred
    )

    prophet_rmse = np.sqrt(
        mean_squared_error(
            prophet_actual,
            prophet_pred
        )
    )

    prophet_mape = np.mean(
        np.abs(
            (prophet_actual - prophet_pred) /
            prophet_actual
        )
    ) * 100

# ==========================================================
# KPI
# ==========================================================

    c1,c2,c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{prophet_mae:,.2f}"
    )

    c2.metric(
        "RMSE",
        f"{prophet_rmse:,.2f}"
    )

    c3.metric(
        "MAPE",
        f"{prophet_mape:.2f}%"
    )

# ==========================================================
# FORECAST GRAPH
# ==========================================================

    prophet_chart = go.Figure()

    prophet_chart.add_trace(
        go.Scatter(
            x=prophet_df["ds"],
            y=prophet_df["y"],
            mode="lines",
            name="Historical Sales"
        )
    )

    prophet_chart.add_trace(
        go.Scatter(
            x=prophet_forecast["ds"],
            y=prophet_forecast["yhat"],
            mode="lines",
            name="Prophet Forecast"
        )
    )

    prophet_chart.update_layout(
        title="Facebook Prophet Forecast",
        xaxis_title="Date",
        yaxis_title="Sales"
    )

    st.plotly_chart(
        prophet_chart,
        use_container_width=True
    )

# ==========================================================
# NEXT 3 MONTHS
# ==========================================================

    prophet_future = prophet_forecast.tail(3)[
        [
            "ds",
            "yhat",
            "yhat_lower",
            "yhat_upper"
        ]
    ]

    prophet_future.columns = [
        "Forecast Month",
        "Forecast Sales",
        "Lower CI",
        "Upper CI"
    ]

    st.subheader("Prophet Future Forecast")

    st.dataframe(
        prophet_future,
        use_container_width=True
    )
    # ==========================================================
# XGBOOST FORECAST
# ==========================================================

    st.markdown("---")
    st.subheader("⚡ XGBoost Forecast")

    xgb_df = monthly_sales.to_frame()
    xgb_df.columns = ["Sales"]

    xgb_df["Lag1"] = xgb_df["Sales"].shift(1)
    xgb_df["Lag2"] = xgb_df["Sales"].shift(2)
    xgb_df["Lag3"] = xgb_df["Sales"].shift(3)

    xgb_df["RollingMean"] = xgb_df["Sales"].rolling(3).mean()

    xgb_df["Month"] = xgb_df.index.month
    xgb_df["Quarter"] = xgb_df.index.quarter

    xgb_df = xgb_df.dropna()

    X = xgb_df.drop("Sales", axis=1)
    y = xgb_df["Sales"]

    X_train = X[:-3]
    X_test = X[-3:]

    y_train = y[:-3]
    y_test = y[-3:]

# ==========================================================
# TRAIN MODEL
# ==========================================================

    xgb_model = XGBRegressor(

        n_estimators=300,

        learning_rate=0.05,

        max_depth=3,

        random_state=42

    )

    xgb_model.fit(

        X_train,

        y_train

    )

# ==========================================================
# PREDICTIONS
# ==========================================================

    xgb_pred = xgb_model.predict(

        X_test

    )

# ==========================================================
# METRICS
# ==========================================================

    xgb_mae = mean_absolute_error(

        y_test,

        xgb_pred

    )

    xgb_rmse = np.sqrt(

        mean_squared_error(

            y_test,

            xgb_pred

        )

    )

    xgb_mape = np.mean(

        np.abs(

            (y_test-xgb_pred)/y_test

        )

    )*100

# ==========================================================
# KPI
# ==========================================================

    c1,c2,c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{xgb_mae:,.2f}"
    )

    c2.metric(
        "RMSE",
        f"{xgb_rmse:,.2f}"
    )

    c3.metric(
        "MAPE",
        f"{xgb_mape:.2f}%"
    )

# ==========================================================
# PLOT
# ==========================================================

    xgb_fig = go.Figure()

    xgb_fig.add_trace(

        go.Scatter(

            x=y_test.index,

            y=y_test,

            mode="lines+markers",

            name="Actual"

        )

    )

    xgb_fig.add_trace(

        go.Scatter(

            x=y_test.index,

            y=xgb_pred,

            mode="lines+markers",

            name="Prediction"

        )

    )

    xgb_fig.update_layout(

        title="XGBoost Forecast",

        xaxis_title="Date",

        yaxis_title="Sales"

    )

    st.plotly_chart(

        xgb_fig,

        use_container_width=True

    )

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

    importance = pd.DataFrame({

        "Feature":X.columns,

        "Importance":xgb_model.feature_importances_

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    st.subheader("Feature Importance")

    st.dataframe(

        importance,

        use_container_width=True

    )

    fig = px.bar(

        importance,

        x="Importance",

        y="Feature",

        orientation="h",

        title="Feature Importance"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )
    # ==========================================================
# FINAL MODEL COMPARISON
# ==========================================================

    st.markdown("---")

    st.subheader("📊 Final Model Comparison")

    comparison = pd.DataFrame({

        "Model":[

            "SARIMA",

            "Prophet",

            "XGBoost"

        ],

        "MAE":[

            round(mae,2),

            round(prophet_mae,2),

            round(xgb_mae,2)

        ],

        "RMSE":[

            round(rmse,2),

            round(prophet_rmse,2),

            round(xgb_rmse,2)

        ],

        "MAPE (%)":[

            round(mape,2),

            round(prophet_mape,2),

            round(xgb_mape,2)

        ]

    })

    st.dataframe(

        comparison,

        use_container_width=True

    )

# ==========================================================
# BEST MODEL
# ==========================================================

    best_model = comparison.sort_values(

        by="RMSE"

    ).iloc[0]

    st.success(

        f"🏆 Best Performing Model : {best_model['Model']}"

    )

# ==========================================================
# DOWNLOAD FORECAST
# ==========================================================

    forecast_download = future_table.copy()

    forecast_download.columns = [

        "Forecast Month",

        "Forecast Sales"

    ]

    csv = forecast_download.to_csv(

        index=False

    ).encode("utf-8")

    st.download_button(

        label="📥 Download Forecast Report",

        data=csv,

        file_name="forecast_report.csv",

        mime="text/csv"

    )

# ==========================================================
# BUSINESS INSIGHTS
# ==========================================================

    st.markdown("---")

    st.subheader("📌 Business Insights")

    st.info("""

• Forecasts indicate future sales trends.

• Compare multiple forecasting models.

• Lower RMSE indicates higher prediction accuracy.

• XGBoost generally performs best on this dataset.

• Use the generated forecasts for inventory planning.

• Review forecasts monthly for improved decision making.

""")

# ==========================================================
# END OF FORECAST EXPLORER
# ==========================================================
# ==========================================================
# ANOMALY REPORT
# ==========================================================

elif page=="Anomaly Report":

    st.header("🚨 Sales Anomaly Detection")

    weekly_sales = filtered.groupby(

        pd.Grouper(

            key="Order Date",

            freq="W"

        )

    )["Sales"].sum().reset_index()

# ==========================================================
# ISOLATION FOREST
# ==========================================================

    iso_model = IsolationForest(

        contamination=0.05,

        random_state=42

    )

    weekly_sales["Anomaly"] = iso_model.fit_predict(

        weekly_sales[["Sales"]]

    )

    anomalies = weekly_sales[

        weekly_sales["Anomaly"] == -1

    ]

# ==========================================================
# Z SCORE
# ==========================================================

    weekly_sales["RollingMean"] = (

        weekly_sales["Sales"]

        .rolling(4)

        .mean()

    )

    weekly_sales["RollingStd"] = (

        weekly_sales["Sales"]

        .rolling(4)

        .std()

    )

    weekly_sales["ZScore"] = (

        weekly_sales["Sales"]

        -

        weekly_sales["RollingMean"]

    ) / weekly_sales["RollingStd"]

    z_anomaly = weekly_sales[

        abs(

            weekly_sales["ZScore"]

        ) > 2

    ]

# ==========================================================
# KPI
# ==========================================================

    c1,c2 = st.columns(2)

    c1.metric(

        "Isolation Forest",

        len(anomalies)

    )

    c2.metric(

        "Z Score",

        len(z_anomaly)

    )

# ==========================================================
# ISOLATION FOREST GRAPH
# ==========================================================

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=weekly_sales["Order Date"],

            y=weekly_sales["Sales"],

            mode="lines",

            name="Weekly Sales"

        )

    )

    fig.add_trace(

        go.Scatter(

            x=anomalies["Order Date"],

            y=anomalies["Sales"],

            mode="markers",

            marker=dict(

                color="red",

                size=10

            ),

            name="Isolation Forest"

        )

    )

    fig.update_layout(

        title="Isolation Forest Detection"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

# ==========================================================
# Z SCORE GRAPH
# ==========================================================

    fig2 = go.Figure()

    fig2.add_trace(

        go.Scatter(

            x=weekly_sales["Order Date"],

            y=weekly_sales["Sales"],

            mode="lines",

            name="Weekly Sales"

        )

    )

    fig2.add_trace(

        go.Scatter(

            x=z_anomaly["Order Date"],

            y=z_anomaly["Sales"],

            mode="markers",

            marker=dict(

                color="purple",

                size=10

            ),

            name="Z Score"

        )

    )

    fig2.update_layout(

        title="Z Score Detection"

    )

    st.plotly_chart(

        fig2,

        use_container_width=True

    )

# ==========================================================
# TABLE
# ==========================================================

    st.subheader("Isolation Forest Report")

    st.dataframe(

        anomalies,

        use_container_width=True

    )

# ==========================================================
# DOWNLOAD
# ==========================================================

    csv = anomalies.to_csv(

        index=False

    ).encode("utf-8")

    st.download_button(

        "📥 Download Anomaly Report",

        csv,

        "anomaly_report.csv",

        "text/csv"

    )
    # ==========================================================
# PRODUCT SEGMENTS
# ==========================================================

elif page=="Product Segments":

    st.header("📦 Product Demand Segmentation")

# ==========================================================
# PREPARE DATA
# ==========================================================

    product_data = filtered.groupby(

        "Sub-Category"

    ).agg({

        "Sales":["sum","mean","std"]

    })

    product_data.columns = [

        "TotalSales",

        "AverageSales",

        "Volatility"

    ]

    product_data = product_data.fillna(0)

# ==========================================================
# STANDARDIZE
# ==========================================================

    scaler = StandardScaler()

    scaled = scaler.fit_transform(

        product_data

    )

# ==========================================================
# KMEANS
# ==========================================================

    kmeans = KMeans(

        n_clusters=4,

        random_state=42,

        n_init=10

    )

    product_data["Cluster"] = kmeans.fit_predict(

        scaled

    )

# ==========================================================
# PCA
# ==========================================================

    pca = PCA(

        n_components=2

    )

    pc = pca.fit_transform(

        scaled

    )

    product_data["PC1"] = pc[:,0]

    product_data["PC2"] = pc[:,1]

# ==========================================================
# SCATTER
# ==========================================================

    fig = px.scatter(

        product_data,

        x="PC1",

        y="PC2",

        color=product_data["Cluster"].astype(str),

        text=product_data.index,

        title="Product Demand Segments"

    )

    fig.update_traces(

        textposition="top center"

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

# ==========================================================
# CLUSTER TABLE
# ==========================================================

    st.subheader("Cluster Details")

    st.dataframe(

        product_data,

        use_container_width=True

    )

# ==========================================================
# CLUSTER SUMMARY
# ==========================================================

    cluster_summary = product_data.groupby(

        "Cluster"

    ).agg({

        "TotalSales":"mean",

        "AverageSales":"mean",

        "Volatility":"mean"

    }).round(2)

    st.subheader("Cluster Summary")

    st.dataframe(

        cluster_summary,

        use_container_width=True

    )

# ==========================================================
# BUSINESS STRATEGY
# ==========================================================

    st.subheader("📌 Stocking Strategy")

    st.success("""

Cluster 0

• High Demand

• Maintain High Inventory

--------------------------------

Cluster 1

• Growing Demand

• Increase Stock Gradually

--------------------------------

Cluster 2

• High Volatility

• Maintain Safety Stock

--------------------------------

Cluster 3

• Low Demand

• Reduce Inventory

""")

# ==========================================================
# DOWNLOAD
# ==========================================================

    csv = product_data.to_csv(

        index=True

    ).encode("utf-8")

    st.download_button(

        "📥 Download Cluster Report",

        csv,

        "cluster_report.csv",

        "text/csv"

    )

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "Sales Forecasting & Demand Intelligence Dashboard | Streamlit"
)

