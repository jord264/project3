import numpy as np
import pandas as pd
import streamlit as st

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

FEATURE_COLUMN = [
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

FEATURE_LABELS_HE = {
    "housing_median_age": "גיל חציוני של הבתים (housing_median_age)",
    "total_rooms": "סה״כ חדרים באזור (total_rooms)",
    "total_bedrooms": "סה״כ חדרי שינה באזור (total_bedrooms)",
    "population": "אוכלוסיית האזור (population)",
    "households": "מספר משקי בית (households)",
    "median_income": "הכנסה חציונית בעשרות אלפי $ (median_income)",
}

# ==============================================================================
# משקולות המודל המאומן ופרמטרי התקנון (Z-score) מתוך המחברת
# ניתן להחליף בערכים המדויקים שהודפסו אצלכם במחברת (w, b, X_mean, X_std)
# ==============================================================================
W = np.array([23699.31, -43122.18, 42536.21, -40023.82, 47712.16, 90688.08], dtype=float)
B = 206864.41

X_MEAN = np.array([28.6331, 2636.5042, 537.8706, 1424.9469, 499.4335, 3.8712], dtype=float)
X_STD = np.array([12.5918, 2185.2696, 421.3851, 1133.2085, 382.2992, 1.8993], dtype=float)


def predict(X, w, b):
    return X @ w + b


# כותרת והסבר על המודל והנתונים
st.markdown(
    """
    <div class="rtl-box">
        <h1>🏠 חיזוי מחירי בתים בקליפורניה (Multiple Linear Regression)</h1>
        <p>
            <strong>מה המודל חוזה?</strong> המודל חוזה את <strong>השווי החציוני של בית (<code>median_house_value</code>)</strong> בדולרים ($) עבור אזור מגורים בקליפורניה.
        </p>
        <p>
            <strong>באמצעות אילו נתונים?</strong> החיזוי מתבצע ישירות באמצעות המשקולות (<code>w</code>) ונקודת החיתוך (<code>b</code>)
            שנלמדו באימון מודל רגרסיה ליניארית על מערך הנתונים <code>California Housing Prices</code> (20,433 אזורים בקליפורניה),
            לאחר תקנון <strong>Z-score</strong> של 6 מאפיינים מספריים: גיל חציוני של הבתים, סה״כ חדרים, סה״כ חדרי שינה, אוכלוסייה, מספר משקי בית והכנסה חציונית.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ממשק הזנת נתונים למשתמש
st.markdown('<div class="rtl-box"><h3>1. הזינו את נתוני האזור לקבלת חיזוי</h3></div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    housing_median_age = st.number_input(
        FEATURE_LABELS_HE["housing_median_age"],
        min_value=1.0,
        max_value=52.0,
        value=29.0,
        step=1.0,
    )
    total_rooms = st.number_input(
        FEATURE_LABELS_HE["total_rooms"],
        min_value=1.0,
        max_value=40000.0,
        value=2127.0,
        step=50.0,
    )
    total_bedrooms = st.number_input(
        FEATURE_LABELS_HE["total_bedrooms"],
        min_value=1.0,
        max_value=7000.0,
        value=435.0,
        step=10.0,
    )

with col2:
    population = st.number_input(
        FEATURE_LABELS_HE["population"],
        min_value=1.0,
        max_value=36000.0,
        value=1166.0,
        step=50.0,
    )
    households = st.number_input(
        FEATURE_LABELS_HE["households"],
        min_value=1.0,
        max_value=6500.0,
        value=409.0,
        step=10.0,
    )
    median_income = st.number_input(
        FEATURE_LABELS_HE["median_income"],
        min_value=0.5,
        max_value=15.0,
        value=3.53,
        step=0.1,
        help="לדוגמה: ערך 3.5 מייצג הכנסה חציונית של $35,000 בשנה",
    )

# חישוב החיזוי באמצעות המשקולות בלבד (לאחר תקנון Z-score של הקלט)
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
scaled_input = (raw_input - X_MEAN) / X_STD
predicted_price = float(predict(scaled_input, W, B))
diff_from_mean = predicted_price - B

st.divider()
st.markdown('<div class="rtl-box"><h3>2. תוצאת החיזוי</h3></div>', unsafe_allow_html=True)

res_col1, res_col2 = st.columns(2)
res_col1.metric(
    label="שווי בית חזוי (Predicted House Value)",
    value=f"${predicted_price:,.2f}",
    delta=f"{diff_from_mean:+,.2f}$ לעומת הממוצע",
)
res_col2.metric(
    label="מחיר ממוצע בנתונים (Intercept b)",
    value=f"${B:,.2f}",
)

# פירוט השפעת כל מאפיין על החיזוי
with st.expander("פירוט חישוב המשקולות ותרומת כל מאפיין לחיזוי"):
    contributions = W * scaled_input
    breakdown_df = pd.DataFrame(
        {
            "מאפיין (Feature)": FEATURE_COLUMN,
            "ערך שהוזן": raw_input,
            "ערך מתוקנן (Z-score)": np.round(scaled_input, 3),
            "משקל המודל (w)": np.round(W, 2),
            "תרומה למחיר ($)": np.round(contributions, 2),
        }
    )
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)
    st.caption(f"נקודת חיתוך (Intercept b): ${B:,.2f} | סכום התרומות + b = ${predicted_price:,.2f}")
