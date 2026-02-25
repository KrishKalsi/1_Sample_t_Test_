import streamlit as st
import numpy as np
from scipy.stats import t, ttest_1samp


def ttest_1samp_fun(X, popmean, alpha, alternative):
    n = len(X)
    x_bar = np.mean(X)
    sigma = np.std(X, ddof=1)
    standard_error = sigma / np.sqrt(n)
    t_calculated = (x_bar - popmean) / standard_error
    df = n - 1

    if alternative == 'two-sided':
        t_table_positive = t.ppf(1 - alpha/2, df)
        t_table_negative = t.ppf(alpha/2, df)
        p_value = 2 * (1 - t.cdf(abs(t_calculated), df))

        result = "Reject H0" if (
            t_calculated < t_table_negative or t_calculated > t_table_positive
        ) else "Fail to Reject H0"

        return {
            "t_stat": t_calculated,
            "critical_negative": t_table_negative,
            "critical_positive": t_table_positive,
            "p_value": p_value,
            "decision": result
        }

    if alternative == 'less':
        t_table_negative = t.ppf(alpha, df)
        p_value = t.cdf(t_calculated, df)

        result = "Reject H0" if t_calculated < t_table_negative else "Fail to Reject H0"

        return {
            "t_stat": t_calculated,
            "critical": t_table_negative,
            "p_value": p_value,
            "decision": result
        }

    if alternative == 'greater':
        t_table_positive = t.ppf(1 - alpha, df)
        p_value = 1 - t.cdf(t_calculated, df)

        result = "Reject H0" if t_calculated > t_table_positive else "Fail to Reject H0"

        return {
            "t_stat": t_calculated,
            "critical": t_table_positive,
            "p_value": p_value,
            "decision": result
        }


# ------------------ UI ------------------

st.title("📊 One Sample t-Test Calculator")

data_input = st.text_input(
    "Enter data (comma separated)",
    "10,12,14,16,18"
)

popmean = st.number_input("Population Mean", value=12.0)
alpha = st.number_input("Alpha (significance level)", value=0.05)

alternative = st.selectbox(
    "Alternative Hypothesis",
    ["two-sided", "less", "greater"]
)

if st.button("Run Test"):

    try:
        X = np.array([float(x.strip()) for x in data_input.split(",")])

        result = ttest_1samp_fun(X, popmean, alpha, alternative)

        st.subheader("📈 Custom Function Result")
        st.write(result)

        scipy_res = ttest_1samp(X, popmean=popmean, alternative=alternative)

        st.subheader("📉 SciPy Result")
        st.write({
            "t_stat": scipy_res.statistic,
            "p_value": scipy_res.pvalue
        })

    except Exception as e:
        st.error(f"Error: {e}")