import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import time
import warnings
import wave
import struct
import io
import math
import base64
warnings.filterwarnings('ignore')

def generate_audio_base64(alert_type, vol=0.5):
    sample_rate = 44100
    buf = io.BytesIO()
    with wave.open(buf, 'w') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        
        if alert_type == 'red':
            duration = 1.2
            n_samples = int(sample_rate * duration)
            for i in range(n_samples):
                t = float(i) / sample_rate
                freq = 600 if int(t / 0.15) % 2 == 0 else 400
                value = int(vol * 32767.0 * math.sin(2.0 * math.pi * freq * t))
                data = struct.pack('<h', value)
                w.writeframesraw(data)
        elif alert_type == 'yellow':
            duration = 0.5
            n_samples = int(sample_rate * duration)
            for i in range(n_samples):
                t = float(i) / sample_rate
                freq = 500
                value = int(vol * 32767.0 * math.sin(2.0 * math.pi * freq * t) * math.exp(-3*t))
                data = struct.pack('<h', value)
                w.writeframesraw(data)
    
    encoded = base64.b64encode(buf.getvalue()).decode()
    return f"data:audio/wav;base64,{encoded}"


st.set_page_config(page_title="10-Min SLA Operations Center", layout="wide", page_icon="⚡")

# --- DATA GENERATION & MAPPING ---
ZONE_COORDS = {
    'Zone C (Central Business)': (12.9716, 77.5946),
    'Zone K (University/Koramangala)': (12.9352, 77.6245),
    'Zone I (Indiranagar Tech)': (12.9784, 77.6408),
    'Zone H (HSR Residential)': (12.9141, 77.6309),
    'Zone M (Malleshwaram Hub)': (12.9907, 77.5505)
}
LOCATIONS = list(ZONE_COORDS.keys())

@st.cache_data
def generate_historical_data(num_rows=15000):
    np.random.seed(42)
    random.seed(42)
    
    order_ids = [f"ORD{100000+i}" for i in range(num_rows)]
    start_date = datetime.now() - timedelta(days=30)
    order_times = [start_date + timedelta(minutes=random.randint(0, 30*24*60)) for _ in range(num_rows)]
    order_times.sort()
    
    traffic_levels = ['Low', 'Medium', 'High']
    warehouse_locs = np.random.choice(LOCATIONS, num_rows)
    traffic = np.random.choice(traffic_levels, num_rows, p=[0.4, 0.4, 0.2])
    
    peak_hour_flag = [1 if (8 <= t.hour <= 10) or (18 <= t.hour <= 21) else 0 for t in order_times]
    distances = np.round(np.random.uniform(0.5, 6.0, num_rows), 1)
    experiences = np.random.choice(['Beginner', 'Intermediate', 'Expert'], num_rows, p=[0.3, 0.5, 0.2])
    item_counts = np.random.randint(1, 15, num_rows)
    
    dispatch_mins = np.random.uniform(1.0, 4.0, num_rows) + (item_counts * 0.1)
    base_speed = 0.4
    travel_mins = distances / base_speed
    
    traffic_mult = {'Low': 1.0, 'Medium': 1.5, 'High': 2.3}
    exp_mult = {'Beginner': 1.2, 'Intermediate': 1.0, 'Expert': 0.85}
    actual_travel_mins = travel_mins * [traffic_mult[t] for t in traffic] * [exp_mult[e] for e in experiences]
    
    random_delays = np.random.uniform(0, 1.5, num_rows)
    peak_delays = np.array(peak_hour_flag) * np.random.uniform(1, 3, num_rows)
    total_delivery_mins = dispatch_mins + actual_travel_mins + random_delays + peak_delays
    
    lats = [ZONE_COORDS[loc][0] + np.random.normal(0, 0.015) for loc in warehouse_locs]
    lons = [ZONE_COORDS[loc][1] + np.random.normal(0, 0.015) for loc in warehouse_locs]

    df = pd.DataFrame({
        'Order_ID': order_ids,
        'Order_Time': order_times,
        'Zone': warehouse_locs,
        'Lat': lats,
        'Lon': lons,
        'Distance_KM': distances,
        'Traffic_Level': traffic,
        'Partner_Experience_Level': experiences,
        'Item_Count': item_counts,
        'Peak_Hour_Flag': ['Yes' if p else 'No' for p in peak_hour_flag],
        'Order_to_Dispatch_Time': dispatch_mins.round(2),
        'Actual_Delivery_Time': total_delivery_mins.round(2),
        'SLA_Breached': ['Yes' if t > 10 else 'No' for t in total_delivery_mins]
    })
    df['Hour_of_Day'] = df['Order_Time'].dt.hour
    return df

df_historical = generate_historical_data(12000)

# --- ML MODEL TRAINING ---
@st.cache_resource
def train_models(data):
    df_ml = data.copy()
    cat_features = ['Traffic_Level', 'Partner_Experience_Level', 'Peak_Hour_Flag', 'Zone']
    df_ml = pd.get_dummies(df_ml, columns=cat_features, drop_first=True)
    
    bool_cols = df_ml.select_dtypes(include=['bool']).columns
    for c in bool_cols: df_ml[c] = df_ml[c].astype(int)
        
    features = ['Distance_KM', 'Item_Count', 'Order_to_Dispatch_Time'] + [col for col in df_ml.columns if col.startswith(('Traffic_Level_', 'Partner_Experience_Level_', 'Peak_Hour_Flag_', 'Zone_'))]
    X = df_ml[features]
    y_class = df_ml['SLA_Breached'].apply(lambda x: 1 if x == 'Yes' else 0)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
    rf_class = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1)
    rf_class.fit(X_train, y_train)
    return rf_class, X.columns.tolist()

rf_model, model_features = train_models(df_historical)

# --- LIVE DATA GENERATOR ---
def generate_live_orders(num_orders=85):
    np.random.seed(int(time.time()) % 100000)
    
    order_ids = [f"LIVE-{random.randint(10000, 99999)}" for _ in range(num_orders)]
    zones = np.random.choice(LOCATIONS, num_orders, p=[0.3, 0.2, 0.2, 0.2, 0.1])
    distances = np.round(np.random.uniform(0.5, 5.5, num_orders), 1)
    traffic = np.random.choice(['Low', 'Medium', 'High'], num_orders, p=[0.2, 0.5, 0.3])
    items = np.random.randint(1, 12, num_orders)
    dispatch_times = np.random.uniform(0.5, 3.5, num_orders)
    
    current_hour = datetime.now().hour
    is_peak = 'Yes' if (8 <= current_hour <= 10) or (18 <= current_hour <= 21) else 'No'
    
    df_live = pd.DataFrame({
        'Order_ID': order_ids,
        'Zone': zones,
        'Distance_KM': distances,
        'Traffic_Level': traffic,
        'Item_Count': items,
        'Order_to_Dispatch_Time': dispatch_times,
        'Peak_Hour_Flag': [is_peak] * num_orders,
        'Partner_Experience_Level': ['Intermediate'] * num_orders, # Defaulting for prediction
        'Lat': [ZONE_COORDS[z][0] + np.random.normal(0, 0.015) for z in zones],
        'Lon': [ZONE_COORDS[z][1] + np.random.normal(0, 0.015) for z in zones],
        'Elapsed_Mins': np.random.uniform(0.5, 12.0, num_orders)
    })
    
    # ML Prediction
    df_ml = pd.DataFrame(0, index=np.arange(num_orders), columns=model_features)
    df_ml['Distance_KM'] = df_live['Distance_KM']
    df_ml['Item_Count'] = df_live['Item_Count']
    df_ml['Order_to_Dispatch_Time'] = df_live['Order_to_Dispatch_Time']
    
    for idx, row in df_live.iterrows():
        if f"Traffic_Level_{row['Traffic_Level']}" in df_ml.columns: df_ml.loc[idx, f"Traffic_Level_{row['Traffic_Level']}"] = 1
        if f"Peak_Hour_Flag_{row['Peak_Hour_Flag']}" in df_ml.columns: df_ml.loc[idx, f"Peak_Hour_Flag_{row['Peak_Hour_Flag']}"] = 1
        if f"Zone_{row['Zone']}" in df_ml.columns: df_ml.loc[idx, f"Zone_{row['Zone']}"] = 1
        if "Partner_Experience_Level_Intermediate" in df_ml.columns: df_ml.loc[idx, "Partner_Experience_Level_Intermediate"] = 1
        
    probs = rf_model.predict_proba(df_ml)[:, 1]
    df_live['Risk_Score'] = probs
    
    # Assign Status based on elapsed time
    statuses = []
    etas = []
    riders = []
    for i, row in df_live.iterrows():
        elapsed = row['Elapsed_Mins']
        risk = row['Risk_Score']
        
        # Calculate ETA
        base_eta = 10 if risk < 0.5 else 15
        remaining = max(0, base_eta - elapsed)
        etas.append(round(remaining, 1))
        
        # Status logic
        if elapsed < row['Order_to_Dispatch_Time']:
            statuses.append('Preparing')
            riders.append('Unassigned')
        elif elapsed < row['Order_to_Dispatch_Time'] + 1.0:
            statuses.append('Picked Up')
            riders.append(f"Rider-{random.randint(100,999)}")
        elif elapsed > 10.0:
            statuses.append('Delayed')
            riders.append(f"Rider-{random.randint(100,999)}")
        else:
            statuses.append('In Transit')
            riders.append(f"Rider-{random.randint(100,999)}")
            
    df_live['Current_Status'] = statuses
    df_live['ETA_Mins'] = etas
    df_live['Assigned_Rider'] = riders
    
    def get_risk_label(score):
        if score < 0.4: return '🟢 Low'
        elif score < 0.7: return '🟠 Medium'
        else: return '🔴 Critical'
        
    df_live['SLA_Risk_Level'] = df_live['Risk_Score'].apply(get_risk_label)
    
    return df_live

# --- SIDEBAR NAVIGATION ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2800/2800160.png", width=90)
st.sidebar.title("⚡ Ops Control Center")
menu = st.sidebar.radio("Navigation", [
    "📡 1. Live Operations Monitor",
    "📋 2. Executive Summary",
    "🗺️ 3. Geo-Spatial Intelligence",
    "🚨 4. Risk Heatmap",
    "💰 5. Financial Impact",
    "📈 6. Optimization Simulator",
    "🤖 7. ML Engine & Smart Routing"
])

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔊 Audio Alerts")
sound_enabled = st.sidebar.toggle("Enable Alert Sound", value=True)
sound_volume = st.sidebar.slider("Volume Control", 0.0, 1.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.info("Role: Senior Operations Intelligence Engineer")

# --- MAIN SECTIONS ---

if menu == "📡 1. Live Operations Monitor":
    # Layout header with refresh
    c1, c2 = st.columns([4, 1])
    c1.title("📡 Live Operations Control Center")
    if c2.button("🔄 Refresh Live Feed", use_container_width=True):
        st.rerun()
        
    st.markdown("Real-time network monitoring, predictive risk analysis, and automated operational alerts.")
    
    # Generate live data
    df_live = generate_live_orders()
    active_orders = len(df_live)
    critical_orders = len(df_live[df_live['Risk_Score'] >= 0.7])
    delayed_orders = len(df_live[df_live['Current_Status'] == 'Delayed'])
    
    # Financial Exposure calculation
    refund_exposure = delayed_orders * 400 + (critical_orders - delayed_orders) * 50
    
    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active Orders", f"{active_orders}")
    k2.metric("Orders at Risk (ML)", f"{critical_orders}", "Critical SLA Threat", delta_color="inverse")
    k3.metric("Currently Delayed", f"{delayed_orders}")
    k4.metric("Live Refund Exposure", f"₹{refund_exposure:,}", "Potential Loss", delta_color="inverse")
    
    st.markdown("---")
    
    col_alerts, col_map = st.columns([1, 1.2])
    
    with col_alerts:
        st.subheader("🚨 Intelligent Alert Engine")
        
        # Alert Generation Logic
        alerts = []
        highest_severity = 'green'
        
        # Flashing Banner CSS
        st.markdown("""
        <style>
        @keyframes flash {
            0% { background-color: #ffcccc; color: #990000; }
            50% { background-color: #ff0000; color: white; }
            100% { background-color: #ffcccc; color: #990000; }
        }
        .flashing-banner {
            animation: flash 1s infinite;
            padding: 15px;
            border-radius: 8px;
            font-weight: bold;
            font-size: 1.1em;
            text-align: center;
            border: 2px solid red;
            margin-bottom: 15px;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # 1. Critical Individual Order SLA Risk (>85%)
        max_order_risk = df_live['Risk_Score'].max()
        if max_order_risk > 0.85:
            highest_severity = 'red'
            alerts.append({
                'type': '🔴 CRITICAL: SLA Breach Risk > 85%',
                'zone': df_live.loc[df_live['Risk_Score'].idxmax(), 'Zone'],
                'msg': f"Individual order risk has reached {(max_order_risk*100):.1f}%! Immediate failure imminent.",
                'action': "FORCE ASSIGN: Override algorithm and dispatch fastest available 'Expert' rider."
            })
            st.markdown(f"<div class='flashing-banner'>🚨 EMERGENCY: SLA BREACH PROBABILITY EXCEEDS 85% IN {alerts[-1]['zone']}</div>", unsafe_allow_html=True)

        # 2. Zone Level SLA Risk
        zone_risk = df_live.groupby('Zone')['Risk_Score'].mean()
        high_risk_zone = zone_risk.idxmax()
        if zone_risk.max() > 0.55:
            if highest_severity != 'red': highest_severity = 'yellow'
            alerts.append({
                'type': '🟠 High SLA Risk',
                'zone': high_risk_zone,
                'msg': f"Average SLA failure probability in {high_risk_zone} has reached ({(zone_risk.max()*100):.1f}%).",
                'action': "Auto-switching radius to 2KM. Re-routing all new orders >2KM to secondary fulfillment."
            })
            
        # 3. Traffic/Dispatch Alert
        high_traffic_cnt = len(df_live[df_live['Traffic_Level'] == 'High'])
        if high_traffic_cnt > (active_orders * 0.25):
            if highest_severity != 'red': highest_severity = 'yellow'
            alerts.append({
                'type': '🟠 High Traffic Network',
                'zone': 'Multiple Zones',
                'msg': f"Severe traffic multipliers detected across {high_traffic_cnt} active orders.",
                'action': "Switching customer frontend ETA promise from '10 Mins' to '15 Mins' dynamically."
            })
            
        # 4. Dispatch Backlog
        preparing_cnt = len(df_live[df_live['Current_Status'] == 'Preparing'])
        if preparing_cnt > (active_orders * 0.35):
            if highest_severity != 'red': highest_severity = 'yellow'
            alerts.append({
                'type': '⚠️ Dispatch Backlog Detected',
                'zone': 'Warehouse Operations',
                'msg': f"{preparing_cnt} orders stuck in 'Preparing' state.",
                'action': "Deploying extra pickers to fulfillment centers immediately."
            })
            
        if sound_enabled and highest_severity != 'green':
            audio_b64 = generate_audio_base64(highest_severity, sound_volume)
            st.markdown(f'<audio autoplay src="{audio_b64}"></audio>', unsafe_allow_html=True)
            
        if not alerts:
            st.success("🟢 All Network Operations are Nominal. No active alerts.")
        else:
            for al in alerts:
                with st.expander(f"{al['type']} - {al['zone']}", expanded=True):
                    st.write(f"**Impact:** {al['msg']}")
                    st.markdown(f"**⚡ Recommended Action:** `{al['action']}`")
                    
        st.info("💡 **AI Prioritization Engine:** ML algorithm is actively analyzing incoming order distances and dispatch speeds. High-risk orders are automatically ranked at the top of the queue below.")

    with col_map:
        st.subheader("🗺️ Live High-Risk Tracking")
        # Color mapping for map
        df_live['Marker_Color'] = df_live['SLA_Risk_Level'].map({'🟢 Low': 'green', '🟠 Medium': 'orange', '🔴 Critical': 'red'})
        
        fig_live = px.scatter_mapbox(df_live, lat='Lat', lon='Lon', color='Marker_Color', 
                                     color_discrete_map={'green':'green', 'orange':'orange', 'red':'red'},
                                     size='Distance_KM',
                                     hover_name='Order_ID', 
                                     hover_data={'Lat':False, 'Lon':False, 'Marker_Color':False, 'Current_Status':True, 'ETA_Mins':True},
                                     zoom=10.5, center=dict(lat=12.97, lon=77.59),
                                     mapbox_style="carto-positron", title="Active Delivery Network")
        fig_live.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
        st.plotly_chart(fig_live, use_container_width=True)
        
    st.markdown("---")
    st.subheader("📋 Live Order Monitoring Panel")
    
    # Filter controls
    f_c1, f_c2, f_c3 = st.columns(3)
    filter_status = f_c1.multiselect("Filter by Status", ['Preparing', 'Picked Up', 'In Transit', 'Delayed'], default=['Preparing', 'Picked Up', 'In Transit', 'Delayed'])
    filter_risk = f_c2.multiselect("Filter by ML Risk", ['🟢 Low', '🟠 Medium', '🔴 Critical'], default=['🟠 Medium', '🔴 Critical'])
    
    # Apply filters
    df_filtered = df_live[df_live['Current_Status'].isin(filter_status) & df_live['SLA_Risk_Level'].isin(filter_risk)]
    
    # Sort by highest risk
    df_filtered = df_filtered.sort_values(by='Risk_Score', ascending=False)
    
    display_cols = ['Order_ID', 'Zone', 'Distance_KM', 'Current_Status', 'ETA_Mins', 'SLA_Risk_Level', 'Assigned_Rider']
    
    # Styling the dataframe
    def color_risk(val):
        color = '#ffebee' if 'Critical' in str(val) else '#fff8e1' if 'Medium' in str(val) else '#e8f5e9'
        return f'background-color: {color}'
        
    st.dataframe(df_filtered[display_cols].style.map(color_risk, subset=['SLA_Risk_Level']), use_container_width=True, height=400)


elif menu == "📋 2. Executive Summary":
    st.title("📋 Executive Summary")
    st.markdown("### Powerful Business Overview")
    
    sla_success_rate = (df_historical['SLA_Breached'] == 'No').mean() * 100
    avg_time = df_historical['Actual_Delivery_Time'].mean()
    
    st.error(f"🚨 **Historical SLA Performance:** The network is critically underperforming. Only **{sla_success_rate:.1f}%** of orders are successfully delivered within the 10-minute promise. The average delivery time is **{avg_time:.1f} minutes**.")
    
    st.markdown("""
    **⚠️ Top 3 Key Bottlenecks Identified:**
    1. **Geometric Constraints (Distance):** Distances > 3km almost guarantee failure due to physical speed limits and road topology.
    2. **Dispatch Paralysis:** Warehouse picking delays (> 2.5 mins) mathematically destroy the SLA before the rider even leaves the store.
    3. **Peak Hour & Traffic Surges:** Order velocity radically outpaces available rider supply during the 6 PM - 9 PM rushes.
    """)
    
    st.markdown("---")
    st.subheader("Global KPI Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Historical Orders", f"{len(df_historical):,}")
    col2.metric("SLA Success Rate", f"{sla_success_rate:.1f}%", "-65% vs Target")
    col3.metric("Avg Delivery Time", f"{avg_time:.1f} min")
    col4.metric("Orders > 15 mins", f"{(df_historical['Actual_Delivery_Time'] > 15).sum():,}")

elif menu == "🗺️ 3. Geo-Spatial Intelligence":
    st.title("🗺️ Geo-Spatial Intelligence")
    st.markdown("Analyze SLA health across critical zones using interactive map intelligence. Green indicates healthy zones, while Orange and Red warn of elevated risk levels requiring immediate managerial intervention.")
    
    zone_stats = df_historical.groupby('Zone').agg(
        Avg_Delivery_Time=('Actual_Delivery_Time', 'mean'),
        SLA_Breach_Pct=('SLA_Breached', lambda x: (x=='Yes').mean()*100),
        Peak_Order_Volume=('Order_ID', 'count'),
        Lat=('Lat', 'mean'),
        Lon=('Lon', 'mean')
    ).reset_index()

    def get_color(val):
        if val <= 60: return 'green'
        elif val <= 75: return 'orange'
        else: return 'red'
        
    def get_health(val):
        if val <= 60: return '🟢 Healthy'
        elif val <= 75: return '🟠 Medium Risk'
        else: return '🔴 High Risk'

    zone_stats['Color'] = zone_stats['SLA_Breach_Pct'].apply(get_color)
    zone_stats['Health'] = zone_stats['SLA_Breach_Pct'].apply(get_health)
    
    fig1 = px.scatter_mapbox(zone_stats, lat='Lat', lon='Lon', size='Peak_Order_Volume', 
                            color='Health', color_discrete_map={'🟢 Healthy':'green', '🟠 Medium Risk':'orange', '🔴 High Risk':'red'},
                            hover_name='Zone', hover_data={'Lat':False, 'Lon':False, 'Health':False, 'Avg_Delivery_Time':':.1f', 'SLA_Breach_Pct':':.1f', 'Peak_Order_Volume':True},
                            zoom=11, mapbox_style="carto-positron", title="Zone Health Overview")
    st.plotly_chart(fig1, use_container_width=True)

elif menu == "🚨 4. Risk Heatmap":
    st.title("🚨 Risk Zone Heatmap")
    df_breach = df_historical[df_historical['SLA_Breached'] == 'Yes']
    fig_heat = px.density_mapbox(df_breach, lat='Lat', lon='Lon', z='Actual_Delivery_Time', radius=10,
                                center=dict(lat=12.97, lon=77.59), zoom=10.5,
                                mapbox_style="carto-positron", title="SLA Breach & Congestion Hotspots Heatmap")
    st.plotly_chart(fig_heat, use_container_width=True)

elif menu == "💰 5. Financial Impact":
    st.title("💰 Financial Loss Analysis")
    AOV = 400 
    COUPON_COST = 50 
    REFUND_COST = AOV 
    LTV = 5000 
    CHURN_RATE_EXTREME_DELAY = 0.05 
    
    df_historical['Delay_Category'] = pd.cut(df_historical['Actual_Delivery_Time'], bins=[-1, 10, 15, 999], labels=['On Time', 'Moderate Delay', 'Extreme Delay'])
    
    mod_delays = (df_historical['Delay_Category'] == 'Moderate Delay').sum()
    ext_delays = (df_historical['Delay_Category'] == 'Extreme Delay').sum()
    
    total_coupon_cost = mod_delays * COUPON_COST
    total_refund_cost = ext_delays * REFUND_COST
    churn_loss = int(ext_delays * CHURN_RATE_EXTREME_DELAY) * LTV
    total_loss = total_coupon_cost + total_refund_cost + churn_loss
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Coupon Cost (Mod. Delay)", f"₹{total_coupon_cost:,.0f}")
    c2.metric("Refund Cost (Ext. Delay)", f"₹{total_refund_cost:,.0f}")
    c3.metric("Churn Risk Loss (LTV)", f"₹{churn_loss:,.0f}")
    c4.metric("Total Estimated Loss", f"₹{total_loss:,.0f}", "-Critical", delta_color="inverse")
    
    fig_loss = px.bar(x=['Coupon Cost', 'Refund Cost', 'Churn Risk Loss'], 
                      y=[total_coupon_cost, total_refund_cost, churn_loss],
                      title="Distribution of Financial Bleed",
                      labels={'x':'Loss Category', 'y':'Amount (INR)'})
    st.plotly_chart(fig_loss, use_container_width=True)

elif menu == "📈 6. Optimization Simulator":
    st.title("📈 Business Impact Simulator")
    
    st.sidebar.markdown("### 🎛️ Simulator Parameters")
    sim_radius = st.sidebar.slider("Maximum Delivery Radius (KM)", 1.0, 6.0, 6.0, 0.5)
    sim_rider_boost = st.sidebar.slider("Increase Rider Count (%)", 0, 100, 0, 10)
    sim_wh_automation = st.sidebar.slider("Warehouse Dispatch Speed Improvement (%)", 0, 50, 0, 5)
    
    df_sim = df_historical.copy()
    df_sim = df_sim[df_sim['Distance_KM'] <= sim_radius]
    
    rider_mult = 1 - (sim_rider_boost / 200) 
    sim_dispatch = df_sim['Order_to_Dispatch_Time'] * (1 - (sim_wh_automation / 100))
    sim_travel = (df_sim['Actual_Delivery_Time'] - df_sim['Order_to_Dispatch_Time']) * rider_mult
    
    df_sim['Sim_Actual_Time'] = sim_dispatch + sim_travel
    sim_sla_success = (df_sim['Sim_Actual_Time'] <= 10).mean() * 100
    
    st.metric("Simulated SLA Success", f"{sim_sla_success:.1f}%")
    st.success(f"By limiting radius to {sim_radius}km and boosting resources by {sim_rider_boost}%, SLA success surges to {sim_sla_success:.1f}%.")

elif menu == "🤖 7. ML Engine & Smart Routing":
    st.title("🤖 Live ML Engine & Smart Routing")
    st.markdown("Real-time AI decision engine for instantaneous route optimization and risk mitigation.")
    
    df_live_mini = generate_live_orders(40)
    
    # 1. Top Alert Banner Placeholder
    banner_placeholder = st.empty()
    audio_placeholder = st.empty()
    
    # Flashing Banner CSS
    st.markdown("""
    <style>
    @keyframes flash {
        0% { background-color: #ffcccc; color: #990000; }
        50% { background-color: #ff0000; color: white; }
        100% { background-color: #ffcccc; color: #990000; }
    }
    .flashing-banner {
        animation: flash 1s infinite;
        padding: 15px;
        border-radius: 8px;
        font-weight: bold;
        font-size: 1.1em;
        text-align: center;
        border: 2px solid red;
        margin-bottom: 15px;
    }
    </style>
    """, unsafe_allow_html=True)
            
    st.markdown("---")
    
    # 2. Live ML Risk Summary Cards
    st.subheader("Live Operations Pulse")
    high_risk_count = len(df_live_mini[df_live_mini['Risk_Score'] > 0.7])
    avg_fail_prob = df_live_mini['Risk_Score'].mean() * 100
    traffic_severity = len(df_live_mini[df_live_mini['Traffic_Level'] == 'High'])
    refund_exp = high_risk_count * 400
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🔴 Active High-Risk Orders", high_risk_count)
    c2.metric("📉 Predicted Fail Rate", f"{avg_fail_prob:.1f}%")
    c3.metric("🚦 High Traffic Nodes", traffic_severity)
    c4.metric("💰 Est. Refund Exposure", f"₹{refund_exp:,}")
    
    st.markdown("---")
    
    col_sim, col_res = st.columns([1, 1])
    
    with col_sim:
        st.subheader("🎛️ Real-Time Decision Simulator")
        with st.form("ml_simulator"):
            s_dist = st.number_input("Distance (KM)", 0.5, 6.0, 3.5, 0.1)
            s_traf = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
            s_peak = st.selectbox("Is Peak Hour?", ["Yes", "No"])
            s_disp = st.number_input("Dispatch Time (mins)", 0.5, 5.0, 2.5, 0.1)
            s_zone = st.selectbox("Zone", LOCATIONS)
            
            submitted = st.form_submit_button("Predict SLA Outcome")
            
    with col_res:
        st.subheader("🎯 Prediction Result Panel")
        if submitted:
            # Predict
            df_pred = pd.DataFrame(0, index=[0], columns=model_features)
            df_pred['Distance_KM'] = s_dist
            df_pred['Item_Count'] = 5 
            df_pred['Order_to_Dispatch_Time'] = s_disp
            
            if f'Traffic_Level_{s_traf}' in df_pred.columns: df_pred[f'Traffic_Level_{s_traf}'] = 1
            if f'Peak_Hour_Flag_{s_peak}' in df_pred.columns: df_pred[f'Peak_Hour_Flag_{s_peak}'] = 1
            if f'Zone_{s_zone}' in df_pred.columns: df_pred[f'Zone_{s_zone}'] = 1
            if 'Partner_Experience_Level_Intermediate' in df_pred.columns: df_pred['Partner_Experience_Level_Intermediate'] = 1
            
            prob_breach = rf_model.predict_proba(df_pred)[0][1]
            prob_pct = prob_breach * 100
            
            # TRIGGER ALERTS based on user simulation
            if prob_breach > 0.85:
                banner_placeholder.markdown(f"<div class='flashing-banner'>🚨 CRITICAL ALERT: SLA Breach Probability {prob_pct:.1f}% in {s_zone}! Action Required: Force Assign Expert Rider.</div>", unsafe_allow_html=True)
                if sound_enabled:
                    audio_b64 = generate_audio_base64('red', sound_volume)
                    audio_placeholder.markdown(f'<audio autoplay src="{audio_b64}"></audio>', unsafe_allow_html=True)
            elif prob_breach > 0.70:
                banner_placeholder.warning(f"⚠️ Warning: Elevated Risk Detected ({prob_pct:.1f}%) in {s_zone}. Consider switching warehouse zones.")
                if sound_enabled:
                    audio_b64 = generate_audio_base64('yellow', sound_volume)
                    audio_placeholder.markdown(f'<audio autoplay src="{audio_b64}"></audio>', unsafe_allow_html=True)
            else:
                banner_placeholder.success(f"✅ Safe SLA Predicted ({prob_pct:.1f}%). Proceed with standard dispatch.")
            
            color = "green" if prob_breach < 0.4 else "orange" if prob_breach < 0.7 else "red"
            
            # 5. Visual Risk Meter (Gauge Chart)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                title={'text': "SLA Breach Risk (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 40], 'color': "lightgreen"},
                        {'range': [40, 70], 'color': "lightyellow"},
                        {'range': [70, 100], 'color': "lightcoral"}
                    ],
                }
            ))
            fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # 4. Live Prediction Result Panel
            if prob_breach > 0.7:
                st.error(f"❌ **High Risk Detected!** ({prob_pct:.1f}%)")
                st.markdown("**⚡ Recommended Actions:**")
                st.markdown("- **Priority 1:** Assign Expert Rider immediately.")
                st.markdown("- **Priority 2:** Switch to secondary micro-warehouse if available.")
            elif prob_breach > 0.4:
                st.warning(f"⚠️ **Moderate Risk Detected.** ({prob_pct:.1f}%)")
                st.markdown("**⚡ Recommended Actions:** Monitor traffic. Increase dispatch priority.")
            else:
                st.success(f"✅ **Safe SLA Predicted.** ({prob_pct:.1f}%)")
                st.markdown("**⚡ Recommended Actions:** Standard sequential dispatch.")
        else:
            st.info("Awaiting simulation parameters. Adjust inputs and click 'Predict SLA Outcome'.")
            
    st.markdown("---")
    
    # 6. Mini Live Order Tracker
    st.subheader("📋 Mini Live Order Tracker")
    st.markdown("Live view of operations flowing through the Smart Routing engine.")
    
    display_df = df_live_mini[['Order_ID', 'ETA_Mins', 'Traffic_Level', 'SLA_Risk_Level', 'Current_Status']]
    
    def color_mini_risk(val):
        color = '#ffebee' if 'Critical' in str(val) else '#fff8e1' if 'Medium' in str(val) else '#e8f5e9'
        return f'background-color: {color}'
        
    st.dataframe(display_df.style.map(color_mini_risk, subset=['SLA_Risk_Level']), use_container_width=True, height=300)
