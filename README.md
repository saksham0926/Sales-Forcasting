# 📈 Sales Forecasting Using Time Series & Machine Learning

A comprehensive **Sales Forecasting** project built with Python that analyzes historical retail sales data and compares multiple forecasting techniques, including **ARIMA/SARIMA, Prophet, and LSTM**.

The project uses historical daily sales data from **2018 to 2023**, evaluates multiple forecasting models using MAE, RMSE, and MAPE, selects the best-performing model, and generates a **90-day future sales forecast**.

---

## 🚀 Project Overview

Accurate sales forecasting helps businesses plan inventory, manage resources, optimize promotions, and make better financial decisions.

This project aims to:

* Analyze historical daily sales
* Identify trends and seasonality
* Analyze weekly, monthly, and yearly patterns
* Compare different time-series forecasting models
* Evaluate forecasting accuracy
* Select the best-performing model
* Generate a 90-day future sales forecast
* Visualize historical and predicted sales

---

## 🛠️ Technologies Used

* **Python**
* **Pandas** – Data manipulation and time-series processing
* **NumPy** – Numerical operations
* **Matplotlib** – Data visualization
* **Seaborn** – Statistical visualization
* **Statsmodels** – ARIMA/SARIMA forecasting
* **Prophet** – Time-series forecasting
* **Scikit-learn** – Data scaling and model evaluation
* **TensorFlow / Keras** – LSTM neural network
* **Jupyter Notebook** – Development environment

---

# 📂 Project Structure

```text
Sales-Forecasting/
│
├── sales_forecasting.ipynb
├── README.md
└── requirements.txt
```

> The dataset is generated programmatically within the notebook using realistic trends, seasonality, promotional effects, and random noise.

---

# 📊 Dataset Overview

The project generates realistic daily retail sales data covering:

```text
Start Date: 2018-01-01
End Date:   2023-12-31
Records:    2,191 days
Columns:    1
```

### Dataset Column

| Column  | Description            |
| ------- | ---------------------- |
| `date`  | Daily transaction date |
| `sales` | Daily sales amount     |

Example:

| Date       |   Sales |
| ---------- | ------: |
| 2018-01-01 | 1049.67 |
| 2018-01-02 | 1213.31 |
| 2018-01-03 | 1398.68 |
| 2018-01-04 | 1441.05 |
| 2018-01-05 | 1147.42 |

---

# 🧪 Data Generation

The dataset is designed to simulate realistic retail sales behavior using several components.

### 1. Trend

Sales gradually increase from approximately **$1,000 to $2,500** over the analysis period.

### 2. Weekly Seasonality

Weekly patterns are simulated using a sinusoidal function.

### 3. Monthly Seasonality

Monthly fluctuations are incorporated to represent recurring monthly purchasing patterns.

### 4. Yearly Seasonality

Annual seasonal behavior is included to simulate changes in sales throughout the year.

### 5. Promotional Events

Promotional sales spikes are added around events such as:

* Black Friday
* Christmas

### 6. Random Noise

Random variation is added to make the dataset more realistic.

---

# 🔍 Exploratory Data Analysis

The project performs several exploratory analyses.

## 📈 Daily Sales Trend

The daily sales chart shows the overall movement of sales between 2018 and 2023.

## 📊 Monthly Sales

Daily sales are aggregated into monthly totals to identify long-term patterns.

## 📅 Weekly Sales

Weekly aggregation is used to understand recurring sales seasonality.

These visualizations help identify:

* Long-term trends
* Seasonal patterns
* Sales fluctuations
* Promotional spikes

---

# ✂️ Train-Test Split

The dataset is divided into:

```text
80% → Training Data
20% → Testing Data
```

The models are trained using the historical training data and evaluated against the unseen test data.

---

# 🤖 Forecasting Models

Three different forecasting approaches are implemented.

---

## 1. ARIMA / SARIMA

The project uses a **SARIMAX** model with:

```text
Order:            (1, 1, 1)
Seasonal Order:   (1, 1, 1, 7)
```

The seasonal period of **7 days** captures weekly sales patterns.

ARIMA/SARIMA is useful for modeling:

* Trend
* Autocorrelation
* Seasonality
* Time-dependent patterns

---

## 2. Prophet

The project uses **Prophet** with:

* Daily seasonality
* Weekly seasonality
* Yearly seasonality
* Holiday effects

Special events such as **Black Friday and Christmas** are incorporated into the model.

Prophet is particularly useful for business forecasting because it can handle:

* Multiple seasonalities
* Trends
* Holidays
* Missing data
* Long-term forecasting

---

## 3. LSTM

A **Long Short-Term Memory (LSTM)** neural network is implemented using TensorFlow/Keras.

The architecture includes:

```text
LSTM Layer
     ↓
Dropout
     ↓
LSTM Layer
     ↓
Dropout
     ↓
Dense Layer
     ↓
Output
```

A sequence length of **30 days** is used to predict future sales.

LSTM is suitable for time-series problems because it can learn complex temporal dependencies.

---

# 📏 Model Evaluation

The forecasting models are evaluated using three metrics.

### MAE – Mean Absolute Error

Measures the average absolute difference between actual and predicted sales.

```text
Lower MAE = Better performance
```

### RMSE – Root Mean Squared Error

Penalizes larger prediction errors more heavily.

```text
Lower RMSE = Better performance
```

### MAPE – Mean Absolute Percentage Error

Measures average prediction error as a percentage.

```text
Lower MAPE = Better performance
```

---

# 🏆 Best Model

After comparing the forecasting models, **Prophet** achieved the best performance.

```text
🏆 Best Model: Prophet
MAPE: 9.27%
```

A MAPE of **9.27%** indicates that the Prophet model performed well on the test period for this simulated dataset.

---

# 📈 Future Sales Forecast

After model comparison, the best-performing model is used to generate a **90-day future sales forecast**.

### Forecast Summary

| Metric               |  Forecast |
| -------------------- | --------: |
| Forecast Period      |   90 Days |
| Next 30 Days Average | $1,821.62 |
| Next 90 Days Average | $2,128.56 |
| Maximum Forecast     | $2,667.43 |
| Selected Model       |   Prophet |
| Test MAPE            |     9.27% |

---

# 💡 Key Insights

Based on the analysis:

* Sales show a clear **long-term upward trend**.
* Weekly, monthly, and yearly seasonality are present in the simulated dataset.
* Promotional periods create noticeable sales spikes.
* Three forecasting approaches were compared: **SARIMA, Prophet, and LSTM**.
* **Prophet achieved the lowest MAPE among the evaluated models**, making it the selected model.
* The Prophet model achieved a test **MAPE of 9.27%**.
* The average forecast for the next 90 days is approximately **$2,128.56 per day**.
* The maximum predicted daily sales value over the 90-day horizon is approximately **$2,667.43**.

---

# 📊 Visualizations

The project generates several visualizations, including:

1. 📈 Daily Sales Over Time
2. 📊 Monthly Sales
3. 📅 Weekly Sales
4. 📈 Actual vs ARIMA Forecast
5. 📈 Actual vs Prophet Forecast
6. 🧠 Actual vs LSTM Forecast
7. ⚖️ Model Error Comparison
8. 📊 MAPE Comparison
9. 🔮 90-Day Future Sales Forecast

---

# ▶️ How to Run the Project

## 1. Clone the Repository

```bash
git clone https://github.com/your-username/Sales-Forecasting.git
```

## 2. Navigate to the Project

```bash
cd Sales-Forecasting
```

## 3. Install Dependencies

Create a `requirements.txt` file containing:

```text
numpy
pandas
matplotlib
seaborn
statsmodels
prophet
scikit-learn
tensorflow
openpyxl
```

Then run:

```bash
pip install -r requirements.txt
```

## 4. Run the Notebook

Open:

```text
sales_forecasting.ipynb
```

using Jupyter Notebook or JupyterLab and execute the cells sequentially.

---

# ⚠️ Important Note

The sales dataset used in this project is **synthetically generated** rather than collected from a real business.

Therefore, the forecasting results demonstrate the modeling workflow and should not be interpreted as actual business predictions.

The reported **9.27% MAPE** applies specifically to this generated dataset and test period.

---

# 🔮 Future Improvements

The project can be further enhanced by:

* Using real-world retail sales datasets
* Adding external variables such as promotions and holidays
* Including product/category-level forecasting
* Performing hyperparameter tuning
* Using XGBoost for forecasting
* Creating ensemble forecasting models
* Adding automated anomaly detection
* Building a **Power BI Sales Forecasting Dashboard**
* Creating an interactive **Streamlit forecasting application**
* Adding confidence intervals to future predictions
* Creating automated forecast reports
* Deploying the forecasting model as a web application

---

# 🎯 Learning Outcomes

Through this project, the following concepts were practiced:

* Time-series analysis
* Exploratory Data Analysis
* Data preprocessing
* Trend analysis
* Seasonality analysis
* ARIMA/SARIMA forecasting
* Prophet forecasting
* LSTM neural networks
* Feature scaling
* Model evaluation
* MAE, RMSE, and MAPE
* Model comparison
* Future forecasting
* Business-oriented data visualization

---

# 👨‍💻 Author

**Saksham Srivastava**

**BCA Student | Data Analyst | Frontend Developer**

---

## ⭐ Support

If you found this project useful, consider giving the repository a **⭐ Star** on GitHub.
