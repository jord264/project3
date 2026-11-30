import os
import numpy as np
import pandas as pd
import streamlit as st
import kagglehub
from sklearn.linear_model import LinearRegression

# הגדרות עמוד
st.set_page_config(
    page_title="חיזוי מחירי בתים בקליפורניה | רגרסיה ליניארית",
    page_icon="🏠",
    layout="wide",
)

# תמיכה ביישור לימין (RTL) עבור טקסט בעברית
st.markdown(
    """
    <style>
    .rtl-box {
        direction: rtl;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

KAGGLE_DATASET = "camnugent/california-housing-prices"
FEATURE_COLUMN = [
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
TARGET_COLUMN = "median_house_value"

FEATURE_LABELS_HE = {
    "housing_median_age": "גיל חציוני של הבתים (housing_median_age)",
    "total_rooms": "סה״כ חדרים באזור (total_rooms)",
    "total_bedrooms": "סה״כ חדרי שינה באזור (total_bedrooms)",
    "population": "אוכלוסיית האזור (population)",
    "households": "מספר משקי בית (households)",
    "median_income": "הכנסה חציונית בעשרות אלפי $ (median_income)",
}


def predict(X, w, b):
    return X @ w + b


def mse(X, y, w, b):
    errors = predict(X, w, b) - y
    return float(np.mean(errors ** 2))


def gradient_descent(X_np, y_np, learning_rate=0.05, num_iterations=1000):
    m, n = X_np.shape
    w = np.zeros(n)
    b = 0.0
    loss_history = [mse(X_np, y_np, w, b)]

    for _ in range(num_iterations):
        errors = (X_np @ w + b) - y_np
        gradient_w = (2.0 / m) * (X_np.T @ errors)
        slope_b = (2.0 / m) * np.sum(errors)
        w = w - learning_rate * gradient_w
        b = b - learning_rate * slope_b
        loss_history.append(mse(X_np, y_np, w, b))

    return w, b, loss_history


@st.cache_resource(show_spinner="טוען נתונים ומאמן את המודל...")
def load_and_train_model():
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    csv_path = os.path.join(path, "housing.csv")
    data = pd.read_csv(csv_path)

    # ניקוי שורות עם ערכים חסרים
    data = data.dropna(subset=[*FEATURE_COLUMN, TARGET_COLUMN]).reset_index(drop=True)

    X = data[FEATURE_COLUMN]
    y = data[TARGET_COLUMN]

    # תקנון Z-score
    X_mean = X.mean()
    X_std = X.std()
    X_scaled = (X - X_mean) / X_std

    X_np = X_scaled.to_numpy(dtype=float)
    y_np = y.to_numpy(dtype=float)

    # אימון מודל Gradient Descent
    w, b, loss_history = gradient_descent(
        X_np, y_np, learning_rate=0.05, num_iterations=1000
    )

    # מודל Baseline (חיזוי הממוצע) ומודל ייחוס sklearn
    w_baseline = np.zeros(len(FEATURE_COLUMN))
    b_baseline = float(np.mean(y_np))

    sk_model = LinearRegression()
    sk_model.fit(X_np, y_np)

    metrics = {
        "n_samples": len(data),
        "baseline_mse": mse(X_np, y_np, w_baseline, b_baseline),
        "gd_mse": mse(X_np, y_np, w, b),
        "sk_mse": mse(X_np, y_np, sk_model.coef_, float(sk_model.intercept_)),
        "mean_price": b_baseline,
    }

    stats = {
        "min": X.min().to_dict(),
        "max": X.max().to_dict(),
        "median": X.median().to_dict(),
    }

    return w, b, X_mean.to_numpy(dtype=float), X_std.to_numpy(dtype=float), metrics, stats


# כותרת והסבר על המודל והנתונים (נדרש לפי הנחיות הפרויקט)
st.markdown(
    """
    <div class="rtl-box">
        <h1>🏠 חיזוי מחירי בתים בקליפורניה (Multiple Linear Regression)</h1>
        <p>
            <strong>מה המודל חוזה?</strong> המודל חוזה את <strong>השווי החציוני של בית (<code>median_house_value</code>)</strong> בדולרים ($) עבור אזור מגורים בקליפורניה.
        </p>
        <p>
            <strong>באמצעות אילו נתונים?</strong> המודל אומן בשיטת <strong>Gradient Descent</strong> על מערך הנתונים
            <code>California Housing Prices</code> (מפקד האוכלוסין בקליפורניה, 20,433 אזורים לאחר ניקוי ערכים חסרים),
            לאחר תקנון <strong>Z-score</strong> של 6 מאפיינים מספריים: גיל חציוני של הבתים, סה״כ חדרים, סה״כ חדרי שינה, אוכלוסייה, מספר משקי בית והכנסה חציונית.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

w, b, x_mean, x_std, metrics, stats = load_and_train_model()

# ממשק הזנת נתונים למשתמש
st.markdown('<div class="rtl-box"><h3>1. הזינו את נתוני האזור לקבלת חיזוי</h3></div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    housing_median_age = st.number_input(
        FEATURE_LABELS_HE["housing_median_age"],
        min_value=1.0,
        max_value=52.0,
        value=float(round(stats["median"]["housing_median_age"], 1)),
        step=1.0,
    )
    total_rooms = st.number_input(
        FEATURE_LABELS_HE["total_rooms"],
        min_value=1.0,
        max_value=40000.0,
        value=float(round(stats["median"]["total_rooms"], 0)),
        step=50.0,
    )
    total_bedrooms = st.number_input(
        FEATURE_LABELS_HE["total_bedrooms"],
        min_value=1.0,
        max_value=7000.0,
        value=float(round(stats["median"]["total_bedrooms"], 0)),
        step=10.0,
    )

with col2:
    population = st.number_input(
        FEATURE_LABELS_HE["population"],
        min_value=1.0,
        max_value=36000.0,
        value=float(round(stats["median"]["population"], 0)),
        step=50.0,
    )
    households = st.number_input(
        FEATURE_LABELS_HE["households"],
        min_value=1.0,
        max_value=6500.0,
        value=float(round(stats["median"]["households"], 0)),
        step=10.0,
    )
    median_income = st.number_input(
        FEATURE_LABELS_HE["median_income"],
        min_value=0.5,
        max_value=15.0,
        value=float(round(stats["median"]["median_income"], 2)),
        step=0.1,
        help="לדוגמה: ערך 3.5 מייצג הכנסה חציונית של $35,000 בשנה",
    )

# חישוב החיזוי (תקנון הקלט לפי ממוצע וסטיית תקן של סט האימון)
raw_input = np.array(
    [
        housing_median_age,
        total_rooms,
        total_bedrooms,
        population,
        households,
        median_income,
    ],
    dtype=float,
)
scaled_input = (raw_input - x_mean) / x_std
predicted_price = float(predict(scaled_input, w, b))
diff_from_mean = predicted_price - metrics["mean_price"]

st.divider()
st.markdown('<div class="rtl-box"><h3>2. תוצאת החיזוי והשוואה לממוצע</h3></div>', unsafe_allow_html=True)

res_col1, res_col2, res_col3 = st.columns(3)
res_col1.metric(
    label="שווי בית חזוי (Predicted House Value)",
    value=f"${predicted_price:,.2f}",
    delta=f"{diff_from_mean:+,.2f}$ לעומת הממוצע",
)
res_col2.metric(
    label="מחיר ממוצע בנתונים (Baseline)",
    value=f"${metrics['mean_price']:,.2f}",
)
res_col3.metric(
    label="שגיאת המודל (Gradient Descent MSE)",
    value=f"{metrics['gd_mse']:,.0f}",
    delta=f"{metrics['gd_mse'] - metrics['baseline_mse']:,.0f} לעומת Baseline",
    delta_color="inverse",
)

# פירוט השפעת כל מאפיין על החיזוי
with st.expander("פירוט חישוב המשקולות ותרומת כל מאפיין לחיזוי"):
    contributions = w * scaled_input
    breakdown_df = pd.DataFrame(
        {
            "מאפיין (Feature)": FEATURE_COLUMN,
            "ערך שהוזן": raw_input,
            "ערך מתוקנן (Z-score)": np.round(scaled_input, 3),
            "משקל המודל (w)": np.round(w, 2),
            "תרומה למחיר ($)": np.round(contributions, 2),
        }
    )
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)
    st.caption(f"נקודת חיתוך (Intercept b): ${b:,.2f} | סכום התרומות + b = ${predicted_price:,.2f}")
