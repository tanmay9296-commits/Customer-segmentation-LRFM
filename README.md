
# 📊 Dynamic Customer Segmentation & Spend Forecasting Dashboard

An interactive **customer analytics and forecasting dashboard** built using **Python and Streamlit**.

The application analyzes customer purchasing behavior using **LRFM (Length, Recency, Frequency, Monetary)** metrics, segments customers using **Time-Series K-Means clustering**, creates customer personas, and forecasts future spending using **Prophet**.

The dashboard also identifies declining customer segments and provides **LRFM-based stabilization recommendations** to help businesses improve customer retention and revenue.

---

# 📌 Project Overview

Understanding customer behavior is important for identifying high-value customers, inactive customers, emerging customers, and segments that may be at risk of churn.

This project combines:

- Customer transaction data
- Customer demographic data
- Customer address data
- LRFM analysis
- Time-series clustering
- Customer segmentation
- Behavioral analysis
- Spend forecasting
- Decline detection
- Retention recommendations

The final output is an interactive dashboard that allows users to explore customer segments and understand their future spending patterns.

---

# 🎯 Project Objectives

The main objectives of this project are:

1. Analyze customer purchasing behavior over time.
2. Calculate LRFM metrics for customers.
3. Segment customers based on their behavioral patterns.
4. Dynamically determine the number of customer clusters.
5. Compare clustering using Euclidean distance and DTW.
6. Create meaningful customer personas.
7. Analyze customer demographics within each segment.
8. Forecast future monthly spending.
9. Detect segments showing declining spending trends.
10. Generate targeted stabilization and retention recommendations.

---

# 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| tslearn | Time-series clustering |
| TimeSeriesKMeans | Customer segmentation |
| TimeSeriesScalerMinMax | Time-series normalization |
| FAISS | Not used in this project |
| Prophet | Future spending forecasting |
| Plotly | Interactive visualizations |
| Scikit-learn | Scaling and clustering evaluation |

---

# 📂 Dataset

The application uses three cleaned CSV files:

```text
Transactions_Cleaned.csv
CustomerDemographic_Cleaned.csv
CustomerAddress_Cleaned.csv
````

All three files must be placed in the **same folder as `app.py`**.

---

## 1. Transactions Dataset

Contains individual customer transaction records.

Important information includes:

* Customer ID
* Transaction date
* Purchase/list price
* Order status

Only transactions with:

```text
Approved
```

status are used for the analytical model.

---

## 2. Customer Demographics Dataset

Contains customer-level demographic information such as:

* Customer ID
* Gender
* Age
* Wealth segment

This information is used to enrich the customer segmentation analysis.

---

## 3. Customer Address Dataset

Contains customer geographic information, including:

* Customer ID
* State

This dataset enables geographic analysis of customer segments.

The three datasets are merged using `customer_id`. 

---

# 🔄 Data Processing Pipeline

The application follows this workflow:

```text
Transactions Data
       +
Demographics Data
       +
Address Data
       │
       ▼
     Merge
       │
       ▼
Filter Approved Transactions
       │
       ▼
Calculate Monthly LRFM
       │
       ▼
Normalize Time-Series Data
       │
       ▼
Time-Series K-Means
       │
       ▼
Customer Segments
       │
       ▼
Customer Personas
       │
       ├──────────────► Segment Analysis
       │
       └──────────────► Spend Forecasting
                              │
                              ▼
                     Decline Detection
                              │
                              ▼
                   Stabilization Actions
```

---

# 📐 LRFM Analysis

The project uses four key customer behavior metrics.

## Length

Measures the customer's tenure based on the number of days between their first and last purchase.

```text
Length = Last Purchase Date - First Purchase Date
```

---

## Recency

Measures how recently a customer made a purchase during a given period.

Higher recency values indicate a longer gap since the customer's last purchase.

---

## Frequency

Measures the number of transactions made by a customer within a month.

---

## Monetary

Measures the total amount spent by the customer during a month.

The project aggregates transactions monthly to calculate:

```text
Frequency = Number of Transactions
Monetary = Total Spending
```

The LRFM features used for segmentation are:

```text
Length
Recency
Frequency
Monetary
```



---

# 🧠 Customer Segmentation

Customer behavior is segmented using **Time-Series K-Means clustering**.

The number of clusters can be dynamically selected through the dashboard.

The available range is:

```text
2 – 8 clusters
```

Users can choose the number of customer segments from the sidebar. 

---

# 📊 Clustering Algorithms

The dashboard supports two distance metrics.

## 1. Euclidean Distance

```text
Euclidean
```

Advantages:

* Faster
* Suitable for simpler time-series patterns
* Computationally efficient

---

## 2. Dynamic Time Warping

```text
DTW
```

DTW is useful when customer spending patterns have similar shapes but occur at different points in time.

Advantages:

* Better for comparing time-series patterns
* More flexible with temporal shifts

However, DTW can take significantly longer to execute on large datasets. 

---

# 📏 Cluster Quality

The project evaluates clustering quality using the **Silhouette Score**.

The dashboard displays:

```text
🟢 Good    > 0.35
🟡 Fair    0.20 – 0.35
🔴 Weak    < 0.20
```

A higher silhouette score generally indicates better separation between customer clusters.

---

# 👥 Customer Personas

After clustering, each customer cluster is assigned a business-friendly persona.

Available personas include:

| Persona                   | Description                                |
| ------------------------- | ------------------------------------------ |
| 🌟 Loyal Champions        | Highly loyal customers                     |
| ⏳ At-Risk Sleepers        | Customers showing inactivity or risk       |
| 👍 Steady Supporters      | Consistent customers                       |
| 🌱 New Potentials         | New customers with potential               |
| 💎 High-Value Occasional  | High-value but less frequent customers     |
| 📉 Low-Value Churning     | Low-value customers showing churn behavior |
| 💬 Engaged but Low-Spend  | Active customers with smaller spending     |
| 🚀 High-Potential Newbies | New customers with strong potential        |

The dashboard dynamically uses the required number of personas based on the selected cluster count.

---

# 🔗 Segment Consolidation

The application combines:

```text
🌟 Loyal Champions
        +
👍 Steady Supporters
        ↓
🌟 Loyal & Steady Champions
```

This consolidated segment is used throughout the downstream analysis.

---

# 📊 Dashboard Features

## 1. Overall Business Performance

The dashboard provides high-level KPIs including:

* Total Revenue
* Total Customers
* Average Revenue per Customer
* Average Order Value

These metrics provide a quick overview of the overall customer base and business performance. 

---

# 2. Cluster Overview

The cluster overview compares customer segments using average:

* Length
* Recency
* Frequency
* Monetary

It also displays the number of customers in each segment.

The dashboard highlights the relationship between customer behavior and value:

```text
Higher Monetary + Frequency
        =
More Valuable Customer

Higher Recency
        =
Customer Drifting Away
```



---

# 3. Customer Distribution

A bar chart shows how customers are distributed across different personas.

This helps identify:

* Largest customer segments
* Smallest customer segments
* Concentration of the customer base



---

# 4. Customer Segment Deep-Dive

Users can select an individual customer persona and explore its characteristics.

The dashboard displays:

* Number of customers
* Percentage of total customers
* Revenue generated by the segment
* Percentage of total revenue



---

# 📈 Behavioral Profile

Each selected segment is analyzed using an LRFM radar chart.

The segment's average LRFM profile is compared against the overall customer average.

The four dimensions are:

```text
Length
Recency
Frequency
Monetary
```

This helps identify the defining behavioral characteristics of each customer group. 

---

# 💎 Wealth Distribution

The dashboard provides a wealth-segment breakdown for the selected customer persona.

This can be used to understand the economic profile of each customer group and support targeted marketing strategies. 

---

# 👤 Gender Distribution

The dashboard also displays gender distribution within each selected customer segment.

This helps identify demographic differences between customer personas. 

---

# 🔮 Future Spend Forecasting

The project uses **Facebook Prophet** to forecast average monthly customer spending for the next:

```text
6 months
```

The forecasting process works at the customer-persona level.

Historical monthly spending is aggregated by persona and then passed to Prophet. 

---

# 📈 Forecast Visualization

The forecast chart contains:

### Dots

Actual historical average spending.

### Solid Line

Predicted future spending.

### Shaded Area

Forecast uncertainty range.

Users can choose:

```text
All Segments
```

or forecast a specific customer persona. 

---

# 📉 Declining Segment Detection

The project includes a stabilization engine that detects customer segments with meaningful forecast declines.

The future forecast window is divided into:

```text
First Half
      vs
Second Half
```

The percentage change between the two averages is calculated.

A segment is flagged only when the forecast declines by more than:

```text
5%
```

The decline is classified as:

```text
Gradual Decline
```

or:

```text
Sharp Decline
```

A sharp decline is defined as a drop of:

```text
20% or more
```

 

---

# 🚨 Decline Annotations

When a declining segment is detected, the forecast chart can display an annotation showing:

* Customer persona
* Percentage decline
* Reason for the decline

The lowest forecast point in the future window is used as the annotation point. 

---

# 🛡️ Stabilization Recommendations

The application generates recommendations based on LRFM signals from declining segments.

The recommendation engine considers:

* Recency
* Frequency
* Monetary value
* Customer tenure
* Decline severity

---

## 📲 Re-activation

For inactive customers:

* Push notifications
* SMS campaigns
* Category-specific discounts
* Return-visit incentives

---

## 🚨 Emergency Re-engagement

For sharply declining segments:

* Essential grocery bundles
* 20–25% promotional offers
* Reduced decision friction

---

## 🗓️ Repeat Purchase Strategy

For customers with low frequency:

* Grocery subscriptions
* Repeat-purchase incentives
* Visit-based rewards

---

## 🛒 Basket Growth

For low-monetary customers:

* Cross-selling
* Checkout promotions
* Threshold-based offers

Example:

```text
Add ₹200 more → Save ₹30
```

---

## 👑 Premium Customer Protection

For high-spending customers:

* Exclusive loyalty tiers
* Cashback
* Monthly spending milestones
* Early product access

---

## 🚀 New Customer Onboarding

For customers with short tenure:

* 90-day reward journeys
* Visit milestones
* Free-item incentives

The stabilization engine generates these recommendations only when the corresponding LRFM signals exist among declining segments. 

---

# 📥 Data Export

The dashboard provides downloadable CSV files.

## Cluster Results

```text
customer_clusters.csv
```

Contains:

* Customer ID
* Cluster
* Persona

## Enriched LRFM Table

```text
customer_enriched_lrfm.csv
```

Contains:

* Customer ID
* Length
* Recency
* Frequency
* Monetary
* Cluster
* Persona



---

# 📁 Project Structure

```text
Customer-Segmentation/
│
├── app.py
├── requirements.txt
├── README.md
│
├── Transactions_Cleaned.csv
├── CustomerDemographic_Cleaned.csv
└── CustomerAddress_Cleaned.csv
```

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone <repository-url>
```

```bash
cd Customer-Segmentation
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

```bash
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Example requirements:

```text
streamlit
pandas
numpy
tslearn
plotly
prophet
scikit-learn
```

---

# ▶️ Running the Application

Run:

```bash
streamlit run app.py
```

The Streamlit dashboard will open in your browser.

---

# 🖥️ Using the Dashboard

### Step 1

Place all three CSV files in the same directory as `app.py`.

### Step 2

Run the application:

```bash
streamlit run app.py
```

### Step 3

Choose the number of clusters:

```text
2 – 8
```

### Step 4

Choose the clustering method:

```text
Euclidean (Fast)
```

or

```text
DTW (Accurate, but slow)
```

### Step 5

Explore:

* Business KPIs
* Customer segments
* LRFM profiles
* Demographics
* Forecasts
* Declining segments
* Stabilization recommendations

---

# 💡 Business Value

This project can help businesses answer important questions such as:

### Customer Value

* Who are our highest-value customers?
* Which segments generate the most revenue?
* How frequently do customers purchase?

### Retention

* Which customer groups are becoming inactive?
* Which segments show declining spending?
* Which customers may be approaching churn?

### Marketing

* Which segments should receive promotions?
* Which customers should receive loyalty benefits?
* How can low-spending customers increase their basket size?

### Forecasting

* Which customer segments are expected to grow?
* Which segments are expected to decline?
* What should the business prepare for over the next six months?

---

# ⚠️ Important Considerations

* The analysis is based on the available cleaned datasets.
* Only approved transactions are included in the analytical model.
* Forecasting requires sufficient historical data.
* DTW clustering can be computationally expensive.
* Customer personas are assigned based on cluster results and predefined persona labels.
* Forecast-based decline detection uses a strict 5% decline threshold.
* Revenue and spending metrics are derived from the transaction data available in the dataset.

---

# 🚀 Future Enhancements

Potential improvements include:

* Real-time customer data integration
* Advanced churn prediction
* Customer lifetime value prediction
* Automated marketing campaign recommendations
* Geographic segmentation
* Product-level purchase analysis
* More advanced RFM/LRFM scoring
* Automated cluster selection
* Hyperparameter optimization
* Advanced forecasting models
* LLM-powered customer insights
* Real-time dashboards
* Automated email/SMS campaign integration

---

# 🎓 Key Skills Demonstrated

This project demonstrates practical experience with:

* Python
* Pandas
* NumPy
* Streamlit
* Customer Analytics
* LRFM Analysis
* Time-Series Analysis
* Time-Series Clustering
* K-Means Clustering
* Dynamic Time Warping
* Silhouette Score
* Prophet Forecasting
* Data Visualization
* Plotly
* Customer Segmentation
* Behavioral Analytics
* Predictive Analytics
* Business Intelligence

---

# 🏁 Conclusion

The **Dynamic Customer Segmentation & Spend Forecasting Dashboard** combines customer behavioral analytics, machine learning, time-series analysis, and forecasting into an interactive business intelligence application.

The system transforms raw transaction and customer information into meaningful customer personas, evaluates their behavior using LRFM metrics, forecasts future spending, detects declining segments, and recommends practical actions to stabilize customer engagement and revenue.

The project demonstrates how machine learning and predictive analytics can be used not only to **understand what happened**, but also to **anticipate what may happen next and identify actions the business can take**.

---

## 👤 Author

**Tanmay Shevale**

Python | Data Analytics | Machine Learning | Customer Segmentation | Time-Series Forecasting | Streamlit

```
```
