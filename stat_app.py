import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import norm
from sklearn.linear_model import LinearRegression



# ==================================================
# ページ設定
# ==================================================

st.set_page_config(
    page_title="Stat Lab Analytics",
    layout="wide"
)

# ==================================================
# CSS
# ==================================================

st.markdown("""
<style>

/* =========================================
   全体背景
========================================= */

.stApp {

    background:
        linear-gradient(
            135deg,
            #0f172a 0%,
            #1e3a8a 45%,
            #2563eb 100%
        );
}

/* =========================================
   全体余白
========================================= */

.block-container {

    padding-top: 2rem;

    padding-left: 2rem;

    padding-right: 2rem;

    max-width: 100%;
}

/* =========================================
   メインタイトル
========================================= */

.main-title {

    font-size: 72px;

    font-weight: 900;

    color: white;

    margin-bottom: 10px;

    letter-spacing: 1px;
}

.sub-title {

    font-size: 22px;

    color: #dbeafe;

    margin-bottom: 40px;
}

/* =========================================
   カードUI
========================================= */

.card {

    background:
        rgba(255,255,255,0.10);

    border-radius: 24px;

    padding: 28px;

    border:
        1px solid rgba(255,255,255,0.15);

    box-shadow:
        0 8px 32px rgba(0,0,0,0.25);

    backdrop-filter:
        blur(14px);

    margin-bottom: 20px;
}

/* =========================================
   セクションタイトル
========================================= */

.section-title {

    font-size: 46px;

    font-weight: 800;

    color: white;

    margin-bottom: 25px;
}

/* =========================================
   通常文字
========================================= */

label,
p,
span,
div {

    color: white;
}

/* =========================================
   subheader
========================================= */

h1,
h2,
h3 {

    color: white !important;
}

/* =========================================
   タブ
========================================= */

.stTabs [data-baseweb="tab-list"] {

    gap: 10px;
}

.stTabs [data-baseweb="tab"] {

    background:
        rgba(255,255,255,0.15);

    border-radius:
        14px 14px 0 0;

    padding:
        12px 22px;

    font-weight:
        700;

    color:
        white;
}

.stTabs [aria-selected="true"] {

    background:
        linear-gradient(
            90deg,
            #3b82f6,
            #2563eb
        ) !important;

    color:
        white !important;
}

/* =========================================
   ボタン
========================================= */

.stButton > button {

    width: 100%;

    background:
        linear-gradient(
            90deg,
            #3b82f6,
            #2563eb
        );

    color:
        white;

    border:
        none;

    border-radius:
        14px;

    padding:
        14px;

    font-size:
        17px;

    font-weight:
        700;

    transition:
        0.2s;
}

.stButton > button:hover {

    transform:
        translateY(-2px);

    box-shadow:
        0 8px 24px rgba(37,99,235,0.45);
}

/* =========================================
   uploader
========================================= */

[data-testid="stFileUploader"] {

    background:
        rgba(255,255,255,0.08);

    border-radius:
        16px;

    padding:
        16px;
}

/* =========================================
   info box
========================================= */

.stInfo {

    background:
        rgba(255,255,255,0.12);

    border-radius:
        14px;

    color:
        white !important;
}

/* =========================================
   Selectbox
========================================= */

.stSelectbox div[data-baseweb="select"] {

    background:
        rgba(255,255,255,0.92);

    border-radius:
        14px;

    color:
        black;
}

/* =========================================
   Number Input
========================================= */

.stNumberInput input {

    background:
        rgba(255,255,255,0.92);

    border-radius:
        14px;

    color:
        black;
}

/* =========================================
   Data Editor
========================================= */

[data-testid="stDataEditor"] {

    border-radius:
        18px;

    overflow:
        hidden;

    border:
        2px solid rgba(255,255,255,0.15);

    box-shadow:
        0 4px 14px rgba(0,0,0,0.15);
}

/* Data Editor内部文字 */

[data-testid="stDataEditor"] * {

    color:
        #111827 !important;
}

/* =========================================
   dataframe
========================================= */

[data-testid="stDataFrame"] {

    border-radius:
        16px;

    overflow:
        hidden;
}

/* =========================================
   結果エリア
========================================= */

.result-card {

    background:
        rgba(255,255,255,0.12);

    border-radius:
        24px;

    padding:
        30px;

    border:
        1px solid rgba(255,255,255,0.15);

    backdrop-filter:
        blur(12px);

    margin-top:
        20px;
}

/* =========================================
   metric
========================================= */

[data-testid="metric-container"] {

    background:
        rgba(255,255,255,0.12);

    border-radius:
        18px;

    padding:
        16px;

    border:
        1px solid rgba(255,255,255,0.12);
}
/* =========================================
   白背景UIの文字を黒に修正
========================================= */

/* Selectbox */
.stSelectbox div[data-baseweb="select"] * {
    color: #111827 !important;
}

/* Number input */
.stNumberInput input {
    color: #111827 !important;
}

/* Text input */
.stTextInput input {
    color: #111827 !important;
}

/* File uploader */
[data-testid="stFileUploader"] * {
    color: #111827 !important;
}

/* Data editor */
[data-testid="stDataEditor"] * {
    color: #111827 !important;
}

/* dropdown menu */
ul[role="listbox"] * {
    color: #111827 !important;
}
            
</style>
""", unsafe_allow_html=True)

# ==================================================
# タイトル
# ==================================================

st.markdown("""

<div class="main-title notranslate">
Stat Lab Analytics
</div>

<div class="sub-title">
工程解析・品質管理・統計解析プラットフォーム
</div>

""", unsafe_allow_html=True)

# ==================================================
# レイアウト
# ==================================================

left, right = st.columns([2, 1])

result_area = st.container()

# ==================================================
# 左：データ入力
# ==================================================

with left:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">データ入力</div>',
        unsafe_allow_html=True
    )

    # 行列数管理

    if "row_count" not in st.session_state:
        st.session_state.row_count = 50

    if "column_count" not in st.session_state:
        st.session_state.column_count = 4

    # ボタン

    btn1, btn2 = st.columns(2)

    with btn1:

        if st.button("＋ 行追加"):

            st.session_state.row_count += 10

    with btn2:

        if st.button("＋ 列追加"):

            st.session_state.column_count += 1

    # 列名

    column_names = []

    for i in range(st.session_state.column_count):

        column_names.append(chr(65 + i))

    # ファイル読込

    uploaded_file = st.file_uploader(
        "CSVまたはExcelファイル読込",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        if uploaded_file.name.endswith(".csv"):

            df = pd.read_csv(uploaded_file)

        else:

            df = pd.read_excel(uploaded_file)

    else:

        df = pd.DataFrame(
            np.nan,
            index=range(st.session_state.row_count),
            columns=column_names
        )

    # 行番号

    df.index = range(1, len(df) + 1)

    # 列名変更

    st.write("列名変更")

    new_columns = []

    cols = st.columns(len(df.columns))

    for i, col in enumerate(df.columns):

        new_col = cols[i].text_input(
            f"{col}",
            value=col
        )

        new_columns.append(new_col)

    df.columns = new_columns

    st.info(
        "Excelから複数セルをコピーして貼り付け可能です"
    )

    # Data Editor

    edited_df = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        height=700,
        hide_index=False
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ==================================================
# 右：解析タブ
# ==================================================

with right:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "正規性検定",
            "Cpk",
            "t検定",
            "F検定",
            "ANOVA",
            "回帰分析",
            "管理図"
        ]
    )

    # ==================================================
    # 正規性検定
    # ==================================================

    with tab1:

        st.subheader("正規性検定")

        column = st.selectbox(
            "列選択",
            edited_df.columns,
            key="normal_col"
        )

        if st.button("正規性検定 実行"):

            data = pd.to_numeric(
                edited_df[column],
                errors="coerce"
            ).dropna()

            stat, p = stats.shapiro(data)

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("解析結果")

                st.metric(
                    "p値",
                    round(p, 5)
                )

                if p > 0.05:
                    st.success("正規性あり")
                else:
                    st.error("正規性なし")

                fig, ax = plt.subplots()

                ax.hist(
                    data,
                    bins=5,
                    density=True,
                    alpha=0.6
                )

                mu = np.mean(data)

                sigma = np.std(
                    data,
                    ddof=1
                )

                x = np.linspace(
                    min(data),
                    max(data),
                    100
                )

                y = norm.pdf(
                    x,
                    mu,
                    sigma
                )

                ax.plot(
                    x,
                    y,
                    linewidth=3
                )

                ax.set_title(
                    "Histogram + Normal Curve"
                )

                st.pyplot(fig)

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    # ==================================================
    # Cpk
    # ==================================================

    with tab2:

        st.subheader("Cpk")

        column = st.selectbox(
            "Cpk列",
            edited_df.columns,
            key="cpk_col"
        )

        USL = st.number_input(
            "USL",
            value=15.0
        )

        LSL = st.number_input(
            "LSL",
            value=5.0
        )

        if st.button("Cpk計算"):

            data = pd.to_numeric(
                edited_df[column],
                errors="coerce"
            ).dropna()

            mean = np.mean(data)

            std = np.std(
                data,
                ddof=1
            )

            cp = (
                (USL - LSL)
                / (6 * std)
            )

            cpk_upper = (
                (USL - mean)
                / (3 * std)
            )

            cpk_lower = (
                (mean - LSL)
                / (3 * std)
            )

            cpk = min(
                cpk_upper,
                cpk_lower
            )

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("Cpk結果")

                result_df = pd.DataFrame({

                    "項目": [
                        "平均",
                        "標準偏差",
                        "Cp",
                        "Cpk"
                    ],

                    "値": [
                        round(mean, 3),
                        round(std, 3),
                        round(cp, 3),
                        round(cpk, 3)
                    ]

                })

                st.dataframe(result_df)

                fig, ax = plt.subplots()

                ax.hist(data, bins=5)

                ax.axvline(
                    USL,
                    color="red",
                    linestyle="--"
                )

                ax.axvline(
                    LSL,
                    color="red",
                    linestyle="--"
                )

                ax.axvline(
                    mean,
                    color="green"
                )

                ax.set_title(
                    "Cpk Histogram"
                )

                st.pyplot(fig)

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    # ==================================================
    # t検定
    # ==================================================

    with tab3:

        st.subheader("t検定")

        col1 = st.selectbox(
            "列1",
            edited_df.columns,
            key="t_col1"
        )

        col2 = st.selectbox(
            "列2",
            edited_df.columns,
            key="t_col2"
        )

        if st.button("t検定 実行"):

            data1 = pd.to_numeric(
                edited_df[col1],
                errors="coerce"
            ).dropna()

            data2 = pd.to_numeric(
                edited_df[col2],
                errors="coerce"
            ).dropna()

            t, p = stats.ttest_ind(
                data1,
                data2
            )

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("t検定結果")

                st.write("t値 =", round(t, 4))
                st.write("p値 =", round(p, 5))

                if p < 0.05:
                    st.error("有意差あり")
                else:
                    st.success("有意差なし")

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    # ==================================================
    # F検定
    # ==================================================

    with tab4:

        st.subheader("F検定")

        col1 = st.selectbox(
            "列1",
            edited_df.columns,
            key="f_col1"
        )

        col2 = st.selectbox(
            "列2",
            edited_df.columns,
            key="f_col2"
        )

        if st.button("F検定 実行"):

            data1 = pd.to_numeric(
                edited_df[col1],
                errors="coerce"
            ).dropna()

            data2 = pd.to_numeric(
                edited_df[col2],
                errors="coerce"
            ).dropna()

            var1 = np.var(data1, ddof=1)
            var2 = np.var(data2, ddof=1)

            F = var1 / var2

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("F検定結果")

                st.write("F値 =", round(F, 4))

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    # ==================================================
    # ANOVA
    # ==================================================

    with tab5:

        st.subheader("ANOVA")

        selected_cols = st.multiselect(
            "列選択",
            edited_df.columns
        )

        if st.button("ANOVA 実行"):

            groups = []

            for col in selected_cols:

                group = pd.to_numeric(
                    edited_df[col],
                    errors="coerce"
                ).dropna()

                groups.append(group)

            F, p = stats.f_oneway(*groups)

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("ANOVA結果")

                st.write("F値 =", round(F, 4))
                st.write("p値 =", round(p, 5))

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    # ==================================================
    # 回帰分析
    # ==================================================

    with tab6:

        st.subheader("回帰分析")

        x_col = st.selectbox(
            "X列",
            edited_df.columns,
            key="x_reg"
        )

        y_col = st.selectbox(
            "Y列",
            edited_df.columns,
            key="y_reg"
        )

        if st.button("回帰分析 実行"):

            reg_df = edited_df[[x_col, y_col]].dropna()

            X = reg_df[[x_col]]

            y = reg_df[y_col]

            model = LinearRegression()

            model.fit(X, y)

            y_pred = model.predict(X)

            r2 = model.score(X, y)

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("回帰分析結果")

                st.write(
                    "R² =",
                    round(r2, 4)
                )

                fig, ax = plt.subplots()

                ax.scatter(X, y)

                ax.plot(
                    X,
                    y_pred,
                    linewidth=3
                )

                ax.set_title(
                    "Regression Analysis"
                )

                st.pyplot(fig)

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    # ==================================================
    # 管理図
    # ==================================================

    with tab7:

        st.subheader("管理図")

        column = st.selectbox(
            "列選択",
            edited_df.columns,
            key="control_col"
        )

        if st.button("管理図 作成"):

            data = pd.to_numeric(
                edited_df[column],
                errors="coerce"
            ).dropna()

            mean = np.mean(data)

            std = np.std(
                data,
                ddof=1
            )

            UCL = mean + 3 * std
            LCL = mean - 3 * std

            with result_area:

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("管理図")

                fig, ax = plt.subplots()

                ax.plot(
                    data.values,
                    marker="o"
                )

                ax.axhline(
                    mean,
                    color="green",
                    linestyle="-"
                )

                ax.axhline(
                    UCL,
                    color="red",
                    linestyle="--"
                )

                ax.axhline(
                    LCL,
                    color="red",
                    linestyle="--"
                )

                ax.set_title(
                    "Control Chart"
                )

                st.pyplot(fig)

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )