# 10-Minute Delivery SLA Optimization Project

## 🚀 Project Overview
This end-to-end data science project analyzes and optimizes ultra-fast delivery operations to ensure orders are delivered within a 10-minute Service Level Agreement (SLA). Designed to simulate a real-world Quick Commerce environment (e.g., Zepto, Blinkit).

## 🛠️ Tech Stack
- **Python** (Pandas, NumPy)
- **Machine Learning** (Scikit-Learn - Random Forest)
- **Data Visualization** (Plotly)
- **Dashboarding** (Streamlit)

## 📊 Key Highlights
1. **Realistic Data Simulation**: Synthetically generated 10,000 rows featuring realistic operational metrics including traffic, weather, distances, and partner experience.
2. **Exploratory Data Analysis (EDA)**: Comprehensive analysis of SLA breaches by time of day, location, and distance.
3. **Root Cause Analysis**: Identified critical bottlenecks like dispatch delays (>2.5 mins) and peak-hour traffic.
4. **Predictive Modeling**: Built a Random Forest classification model to predict SLA breaches before dispatch.
5. **Live Simulator**: Engineered a real-time order simulator to dynamically display incoming orders and predict their breach risk.

## 💡 Business Recommendations
1. **📍 Dynamic Delivery Zones**: Shrink 10-min serviceable radius from 3km to 2km during 'High Traffic'.
2. **📦 Inventory Pre-positioning**: Stock high-demand micro-fulfillment centers heavily with top SKUs during peak hours (18:00 - 21:00).
3. **🏍️ Smart Partner Allocation**: Route orders > 2km to 'Expert' delivery partners; keep 'Beginners' within 1km.
4. **⚡ Dispatch Bottleneck Mitigation**: Dispatch times over 2.5 mins drastically raise SLA failure risk. Use automated conveyor sorting for orders > 5 items.
5. **🌦️ Weather Surge Pricing & Buffers**: During 'Rain' or 'Fog', automatically switch customer expectation messaging to a 15-minute SLA.
6. **🏆 Performance Incentives**: Create a gamified tier system. Bottom 5% partners undergo re-training, while Top 5% receive micro-bonuses.

## 💻 How to Run Locally
1. Open your terminal or Anaconda prompt.
2. Navigate to the project directory: `cd "c:\Users\MOHD REHAN\Desktop\quick commerce\sla_optimization"`
3. Install dependencies: `pip install -r requirements.txt`
4. Launch the dashboard: `streamlit run app.py`
