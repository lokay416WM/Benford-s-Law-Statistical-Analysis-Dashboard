
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import kstwo
from decimal import Decimal, InvalidOperation
from datetime import date
from io import BytesIO

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Benford's Law Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Benford's Law Statistical Analysis")
st.write(
    "Upload financial or numerical data, filter the records, "
    "and compare actual distributions against Benford's Law."
)

st.divider()

# --------------------------------------------------
# BENFORD FUNCTIONS
# --------------------------------------------------

def get_significant_digits(value):
    """Extract the first significant digits from a number."""
    try:
        if pd.isna(value):
            return None

        number = abs(float(value))

        if number == 0 or not np.isfinite(number):
            return None

        decimal_number = Decimal(format(number, ".15g")).normalize()
        digits = "".join(str(d) for d in decimal_number.as_tuple().digits)

        digits = digits.lstrip("0")

        if not digits:
            return None

        return digits

    except (ValueError, TypeError, InvalidOperation):
        return None


def benford_analysis(values, number_of_digits):
    """Calculate actual and expected Benford distributions."""

    if number_of_digits == 1:
        possible_digits = list(range(1, 10))
    else:
        possible_digits = list(range(10, 100))

    expected = np.array([
        np.log10(1 + 1 / digit)
        for digit in possible_digits
    ])

    extracted = []

    for value in values:
        digits = get_significant_digits(value)

        if digits is not None and len(digits) >= number_of_digits:
            first_digits = int(digits[:number_of_digits])

            if first_digits in possible_digits:
                extracted.append(first_digits)

    if len(extracted) == 0:
        return None

    counts = pd.Series(extracted).value_counts()

    actual_counts = np.array([
        counts.get(digit, 0)
        for digit in possible_digits
    ])

    actual = actual_counts / len(extracted)

    # Kolmogorov-Smirnov statistic
    actual_cumulative = np.cumsum(actual)
    expected_cumulative = np.cumsum(expected)

    ks_statistic = np.max(
        np.abs(actual_cumulative - expected_cumulative)
    )

    # Approximate KS p-value
    sample_size = len(extracted)
    p_value = float(
        kstwo.sf(ks_statistic * np.sqrt(sample_size), sample_size)
    )

    results = pd.DataFrame({
        "Digit": possible_digits,
        "Actual Count": actual_counts,
        "Actual Distribution": actual,
        "Benford Distribution": expected,
        "Difference": actual - expected
    })

    return {
        "results": results,
        "sample_size": sample_size,
        "ks_statistic": ks_statistic,
        "p_value": p_value
    }


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

st.header("1. Upload Your Data")

uploaded_file = st.file_uploader(
    "Upload a CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:
    st.info("Please upload a CSV or Excel file to begin.")
    st.stop()

try:
    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

except Exception as error:
    st.error(f"Unable to read the uploaded file: {error}")
    st.stop()

if df.empty:
    st.error("The uploaded file contains no records.")
    st.stop()

st.success("File uploaded successfully!")

st.write("Preview of uploaded data:")
st.dataframe(df.head(10), use_container_width=True)

# --------------------------------------------------
# COLUMN SELECTION
# --------------------------------------------------

st.header("2. Select Your Analysis Column")

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

if not numeric_columns:
    st.error("Your file must contain at least one numeric column.")
    st.stop()

selected_column = st.selectbox(
    "Select the numerical column for Benford analysis:",
    numeric_columns
)

# --------------------------------------------------
# DATA FILTERING
# --------------------------------------------------

st.header("3. Filter Your Data")

filtered_df = df.copy()

with st.expander("Open data filters", expanded=True):

    # Filter 1: Date range
    date_columns = [
        col for col in df.columns
        if "date" in str(col).lower()
        or pd.api.types.is_datetime64_any_dtype(df[col])
    ]

    if date_columns:
        date_column = st.selectbox(
            "Filter 1: Select date column",
            date_columns
        )

        converted_dates = pd.to_datetime(
            filtered_df[date_column],
            errors="coerce"
        )

        valid_dates = converted_dates.dropna()

        if not valid_dates.empty:
            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()

            date_range = st.date_input(
                "Choose date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )

            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                start_date, end_date = date_range

                filtered_df = filtered_df[
                    converted_dates.dt.date.between(
                        start_date, end_date
                    )
                ]

    # Filter 2: Category
    categorical_columns = [
        col for col in df.select_dtypes(
            include=["object", "category", "string"]
        ).columns
        if col not in date_columns
    ]

    if categorical_columns:
        category_column = st.selectbox(
            "Filter 2: Select category column",
            categorical_columns
        )

        category_options = sorted(
            filtered_df[category_column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_categories = st.multiselect(
            "Choose categories (leave blank for all)",
            category_options
        )

        if selected_categories:
            filtered_df = filtered_df[
                filtered_df[category_column]
                .astype(str)
                .isin(selected_categories)
            ]

    # Filter 3: Numerical range
    numeric_values = pd.to_numeric(
        filtered_df[selected_column],
        errors="coerce"
    ).dropna()

    if not numeric_values.empty:
        minimum = float(numeric_values.min())
        maximum = float(numeric_values.max())

        st.write("Filter 3: Numerical amount range")

        if minimum < maximum:
            amount_range = st.slider(
                "Select minimum and maximum amounts",
                min_value=minimum,
                max_value=maximum,
                value=(minimum, maximum)
            )

            filtered_df = filtered_df[
                pd.to_numeric(
                    filtered_df[selected_column],
                    errors="coerce"
                ).between(amount_range[0], amount_range[1])
            ]

        else:
            st.caption("All available amounts have the same value.")

st.write(f"Records remaining after filtering: **{len(filtered_df):,}**")

if filtered_df.empty:
    st.warning("No records remain after filtering.")
    st.stop()

# --------------------------------------------------
# SUMMARY STATISTICS
# --------------------------------------------------

st.header("4. Summary Statistics")

analysis_values = pd.to_numeric(
    filtered_df[selected_column],
    errors="coerce"
).dropna()

valid_values = analysis_values[
    (analysis_values != 0) &
    np.isfinite(analysis_values)
]

if len(valid_values) == 0:
    st.error("No valid nonzero numerical values remain.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(filtered_df):,}")
col2.metric("Valid Nonzero Values", f"{len(valid_values):,}")
col3.metric("Average", f"{valid_values.mean():,.2f}")
col4.metric("Median", f"{valid_values.median():,.2f}")

summary = pd.DataFrame({
    "Statistic": [
        "Count",
        "Mean",
        "Median",
        "Standard Deviation",
        "Minimum",
        "Maximum",
        "Total"
    ],
    "Value": [
        len(valid_values),
        valid_values.mean(),
        valid_values.median(),
        valid_values.std(),
        valid_values.min(),
        valid_values.max(),
        valid_values.sum()
    ]
})

st.dataframe(summary, use_container_width=True)

# --------------------------------------------------
# FIRST DIGIT ANALYSIS
# --------------------------------------------------

st.header("5. First-Digit Benford Analysis")

first_digit = benford_analysis(valid_values, 1)

if first_digit is not None:

    result = first_digit["results"]

    fig1 = go.Figure()

    fig1.add_trace(go.Bar(
        x=result["Digit"].astype(str),
        y=result["Actual Distribution"] * 100,
        name="Actual Distribution"
    ))

    fig1.add_trace(go.Scatter(
        x=result["Digit"].astype(str),
        y=result["Benford Distribution"] * 100,
        name="Benford Distribution",
        mode="lines+markers"
    ))

    fig1.update_layout(
        title="Actual vs. Expected First-Digit Distribution",
        xaxis_title="First Digit",
        yaxis_title="Percentage",
        barmode="group"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.dataframe(
        result.style.format({
            "Actual Distribution": "{:.2%}",
            "Benford Distribution": "{:.2%}",
            "Difference": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("First-Digit KS Test")

    st.metric(
        "KS Statistic",
        f"{first_digit['ks_statistic']:.4f}"
    )

    st.metric(
        "Approximate KS p-value",
        f"{first_digit['p_value']:.4f}"
    )

    if first_digit["p_value"] < 0.05:
        st.error(
            "The distribution is statistically different "
            "from Benford's distribution at the 5% significance level."
        )
    else:
        st.success(
            "There is insufficient evidence to conclude that "
            "the distribution differs from Benford's distribution "
            "at the 5% significance level."
        )

else:
    st.warning("Not enough valid values for first-digit analysis.")

# --------------------------------------------------
# FIRST TWO DIGIT ANALYSIS
# --------------------------------------------------

st.header("6. First-Two-Digit Benford Analysis")

second_digit = benford_analysis(valid_values, 2)

if second_digit is not None:

    result2 = second_digit["results"]

    fig2 = go.Figure()

    fig2.add_trace(go.Bar(
        x=result2["Digit"].astype(str),
        y=result2["Actual Distribution"] * 100,
        name="Actual Distribution"
    ))

    fig2.add_trace(go.Scatter(
        x=result2["Digit"].astype(str),
        y=result2["Benford Distribution"] * 100,
        name="Benford Distribution",
        mode="lines"
    ))

    fig2.update_layout(
        title="Actual vs. Expected First-Two-Digit Distribution",
        xaxis_title="First Two Digits",
        yaxis_title="Percentage",
        xaxis=dict(
            tickmode="linear",
            tick0=10,
            dtick=5
        )
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        result2.style.format({
            "Actual Distribution": "{:.2%}",
            "Benford Distribution": "{:.2%}",
            "Difference": "{:.2%}"
        }),
        use_container_width=True,
        height=400
    )

    st.subheader("First-Two-Digit KS Test")

    st.metric(
        "KS Statistic",
        f"{second_digit['ks_statistic']:.4f}"
    )

    st.metric(
        "Approximate KS p-value",
        f"{second_digit['p_value']:.4f}"
    )

    if second_digit["p_value"] < 0.05:
        st.error(
            "The distribution is statistically different "
            "from Benford's distribution at the 5% significance level."
        )
    else:
        st.success(
            "There is insufficient evidence to conclude that "
            "the distribution differs from Benford's distribution "
            "at the 5% significance level."
        )

else:
    st.warning("Not enough valid values for first-two-digit analysis.")

# --------------------------------------------------
# DOWNLOAD REPORTS
# --------------------------------------------------

st.header("7. Download and Share Your Analysis")

if first_digit is not None and second_digit is not None:

    combined_results = pd.concat([
        first_digit["results"].assign(Analysis="First Digit"),
        second_digit["results"].assign(Analysis="First Two Digits")
    ], ignore_index=True)

    st.download_button(
        "Download Benford Analysis (CSV)",
        data=combined_results.to_csv(index=False).encode("utf-8"),
        file_name="benford_analysis.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Summary Statistics (CSV)",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="summary_statistics.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Filtered Data (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_data.csv",
        mime="text/csv"
    )

    report = f"""BENFORD'S LAW ANALYSIS REPORT

Column Analyzed: {selected_column}

Records After Filtering: {len(filtered_df)}

Valid Nonzero Numerical Values: {len(valid_values)}

FIRST DIGIT ANALYSIS

KS Statistic: {first_digit['ks_statistic']:.6f}
Approximate KS p-value: {first_digit['p_value']:.6f}

FIRST TWO DIGIT ANALYSIS

KS Statistic: {second_digit['ks_statistic']:.6f}
Approximate KS p-value: {second_digit['p_value']:.6f}

SUMMARY STATISTICS

{summary.to_string(index=False)}
"""

    st.download_button(
        "Download Complete Analysis Report (TXT)",
        data=report,
        file_name="benford_report.txt",
        mime="text/plain"
    )

    fig1_html = fig1.to_html(full_html=True, include_plotlyjs="cdn")
    fig2_html = fig2.to_html(full_html=True, include_plotlyjs="cdn")

    st.download_button(
        "Download First-Digit Visualization (HTML)",
        data=fig1_html,
        file_name="first_digit_chart.html",
        mime="text/html"
    )

    st.download_button(
        "Download First-Two-Digit Visualization (HTML)",
        data=fig2_html,
        file_name="first_two_digit_chart.html",
        mime="text/html"
    )

st.divider()

st.caption(
    "Benford's Law Statistical Analysis Dashboard | "
    "Created with Python, Streamlit, NumPy, Pandas, SciPy and Plotly."
)
