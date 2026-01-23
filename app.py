import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

st.set_page_config(page_title="Analiza dataset", layout="wide")
st.title("Aplicatie Streamlit - Analiza Dataset")

def read_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw = uploaded_file.getvalue()
        try:
            return pd.read_csv(io.BytesIO(raw))
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Format neacceptat")

def is_categorical(series):
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
        return True
    n = len(series.dropna())
    if n == 0:
        return False
    nunique = series.dropna().nunique()
    return nunique <= 50 or (nunique / n) <= 0.2

def iqr_outliers_mask(s):
    x = pd.to_numeric(s, errors="coerce")
    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series([False] * len(x), index=x.index), q1, q3, iqr
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (x < lower) | (x > upper)
    mask = mask.fillna(False)
    return mask, q1, q3, iqr

with st.sidebar:
    st.header("Incarcare fisier")
    uploaded = st.file_uploader("Incarca CSV sau Excel", type=["csv", "xlsx", "xls"])

if not uploaded:
    st.info("Incarca un fisier pentru a continua")
    st.stop()

try:
    df = read_file(uploaded)
except Exception as e:
    st.error(str(e))
    st.stop()

if df is None or df.empty:
    st.error("Dataset gol")
    st.stop()

st.success(f"Fisier incarcat corect | Randuri: {len(df)} | Coloane: {df.shape[1]}")

tabs = st.tabs(["Cerinta 1", "Cerinta 2", "Cerinta 3", "Cerinta 4", "Cerinta 5", "ML"])

with tabs[0]:
    st.subheader("Primele 10 randuri")
    st.dataframe(df.head(10), use_container_width=True)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if is_categorical(df[c]) and c not in numeric_cols]

    filtered = df.copy()
    rows_before = len(filtered)

    with st.sidebar:
        st.header("Filtrare")
        if numeric_cols:
            st.subheader("Coloane numerice")
            for col in numeric_cols:
                s0 = pd.to_numeric(filtered[col], errors="coerce")
                s = s0.dropna()
                if s.empty:
                    continue
                lo, hi = float(s.min()), float(s.max())
                if np.isclose(lo, hi):
                    continue
                sel = st.slider(f"{col}", lo, hi, (lo, hi))
                s_all = pd.to_numeric(filtered[col], errors="coerce")
                mask = s_all.isna() | ((s_all >= sel[0]) & (s_all <= sel[1]))
                filtered = filtered[mask]

        if categorical_cols:
            st.subheader("Coloane categorice")
            for col in categorical_cols:
                options = sorted(filtered[col].dropna().astype(str).unique().tolist())
                selected = st.multiselect(col, options, default=options)
                s = filtered[col]
                mask = s.isna() | s.astype(str).isin(selected)
                filtered = filtered[mask]

    rows_after = len(filtered)

    st.subheader("Rezultate filtrare")
    c1, c2, c3 = st.columns(3)
    c1.metric("Randuri inainte", f"{rows_before}")
    c2.metric("Randuri dupa", f"{rows_after}")
    c3.metric("Diferenta", f"{rows_after - rows_before}")

    st.subheader("Dataframe filtrat")
    st.dataframe(filtered, use_container_width=True)

with tabs[1]:
    base = filtered if "filtered" in locals() else df

    st.header("CERINTA 2 - Analiza dataset")

    st.subheader("Dimensiune dataset")
    st.write(f"Randuri: {base.shape[0]}")
    st.write(f"Coloane: {base.shape[1]}")

    st.subheader("Tipuri de date")
    dtypes_df = pd.DataFrame({"Coloana": base.columns, "Tip": base.dtypes.astype(str)})
    st.dataframe(dtypes_df, use_container_width=True)

    st.subheader("Valori lipsa")
    missing_count = base.isna().sum()
    missing_percent = (missing_count / len(base)) * 100
    missing_df = pd.DataFrame({
        "Coloana": base.columns,
        "Valori lipsa": missing_count.values,
        "Procent (%)": missing_percent.round(2).values
    })
    missing_only = missing_df[missing_df["Valori lipsa"] > 0].sort_values("Procent (%)", ascending=False)

    if missing_only.empty:
        st.success("Nu exista valori lipsa")
    else:
        st.dataframe(missing_only, use_container_width=True)
        fig = px.bar(missing_only, x="Coloana", y="Procent (%)", title="Procent valori lipsa pe coloana")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistici descriptive coloane numerice")
    numeric_df = base.select_dtypes(include="number")
    if numeric_df.empty:
        st.info("Nu exista coloane numerice")
    else:
        desc = numeric_df.describe().T
        desc["median"] = numeric_df.median()
        desc = desc[["mean", "median", "std", "min", "25%", "50%", "75%", "max"]].round(2)
        st.dataframe(desc, use_container_width=True)

with tabs[2]:
    base = filtered if "filtered" in locals() else df
    st.header("CERINTA 3 - Analiza coloana numerica")

    numeric_cols = [c for c in base.columns if pd.api.types.is_numeric_dtype(base[c])]
    if not numeric_cols:
        st.info("Nu exista coloane numerice")
    else:
        col = st.selectbox("Selecteaza o coloana numerica", numeric_cols)
        bins = st.slider("Numar bins", 10, 100, 30)

        s = pd.to_numeric(base[col], errors="coerce")
        s_nonnull = s.dropna()

        c1, c2, c3 = st.columns(3)
        c1.metric("Media", f"{s_nonnull.mean():.4g}" if not s_nonnull.empty else "N/A")
        c2.metric("Mediana", f"{s_nonnull.median():.4g}" if not s_nonnull.empty else "N/A")
        c3.metric("Deviație standard", f"{s_nonnull.std(ddof=1):.4g}" if len(s_nonnull) > 1 else "N/A")

        if s_nonnull.empty:
            st.warning("Coloana selectata are doar valori lipsa")
        else:
            fig1 = px.histogram(base, x=col, nbins=bins, title=f"Histogram - {col}")
            st.plotly_chart(fig1, use_container_width=True)

            fig2 = px.box(base, y=col, points="outliers", title=f"Box plot - {col}")
            st.plotly_chart(fig2, use_container_width=True)

with tabs[3]:
    base = filtered if "filtered" in locals() else df
    st.header("CERINTA 4 - Analiza coloana categorica")

    numeric_cols = [c for c in base.columns if pd.api.types.is_numeric_dtype(base[c])]
    cat_cols = [c for c in base.columns if is_categorical(base[c]) and c not in numeric_cols]

    if not cat_cols:
        st.info("Nu exista coloane categorice")
    else:
        col = st.selectbox("Selecteaza o coloana categorica", cat_cols)
        s = base[col].astype("object")

        freq = s.fillna("NaN").astype(str).value_counts(dropna=False)
        freq_df = freq.reset_index()
        freq_df.columns = ["Valoare", "Frecventa"]
        freq_df["Procent (%)"] = (freq_df["Frecventa"] / freq_df["Frecventa"].sum() * 100).round(2)

        fig = px.bar(freq_df, x="Valoare", y="Frecventa", title=f"Count plot - {col}")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Frecvente")
        st.dataframe(freq_df, use_container_width=True)

with tabs[4]:
    base = filtered if "filtered" in locals() else df
    st.header("CERINTA 5 - Corelatii si outlieri")

    numeric_cols = [c for c in base.columns if pd.api.types.is_numeric_dtype(base[c])]
    if len(numeric_cols) < 2:
        st.info("Ai nevoie de cel putin 2 coloane numerice")
    else:
        st.subheader("Matrice de corelatie")
        corr_df = base[numeric_cols].corr(method="pearson")
        fig_corr = px.imshow(corr_df, text_auto=True, title="Heatmap corelatii (Pearson)")
        st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("Scatter plot + Pearson")
        c1, c2 = st.columns(2)
        with c1:
            xcol = st.selectbox("Variabila X", numeric_cols, index=0)
        with c2:
            ycol = st.selectbox("Variabila Y", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)

        pair = base[[xcol, ycol]].copy()
        pair[xcol] = pd.to_numeric(pair[xcol], errors="coerce")
        pair[ycol] = pd.to_numeric(pair[ycol], errors="coerce")
        pair_nonnull = pair.dropna()

        if pair_nonnull.empty:
            st.warning("Nu exista suficiente date (fara NaN) pentru corelatie si scatter")
        else:
            r = pair_nonnull[xcol].corr(pair_nonnull[ycol], method="pearson")
            st.metric("Coeficient Pearson r", f"{r:.4f}" if pd.notna(r) else "N/A")
            fig_sc = px.scatter(pair_nonnull, x=xcol, y=ycol, trendline="ols", title=f"Scatter: {xcol} vs {ycol}")
            st.plotly_chart(fig_sc, use_container_width=True)

        st.subheader("Outlieri (IQR) pe fiecare coloana numerica")
        out_rows = []
        for col in numeric_cols:
            mask, q1, q3, iqr = iqr_outliers_mask(base[col])
            count = int(mask.sum())
            denom = int(pd.to_numeric(base[col], errors="coerce").notna().sum())
            pct = (count / denom * 100) if denom > 0 else 0.0
            out_rows.append({
                "Coloana": col,
                "Outlieri": count,
                "Procent (%)": round(pct, 2),
                "Q1": float(q1) if pd.notna(q1) else np.nan,
                "Q3": float(q3) if pd.notna(q3) else np.nan,
                "IQR": float(iqr) if pd.notna(iqr) else np.nan
            })
        out_df = pd.DataFrame(out_rows).sort_values("Procent (%)", ascending=False)
        st.dataframe(out_df, use_container_width=True)

        st.subheader("Vizualizare outlieri")
        col_out = st.selectbox("Selecteaza coloana numerica pentru vizualizare outlieri", numeric_cols)
        s = pd.to_numeric(base[col_out], errors="coerce")
        mask, q1, q3, iqr = iqr_outliers_mask(s)
        vis_df = pd.DataFrame({col_out: s, "outlier": mask.map({True: "outlier", False: "normal"})})

        fig_box = px.box(vis_df, y=col_out, points="all", color="outlier", title=f"Box plot cu outlieri - {col_out}")
        st.plotly_chart(fig_box, use_container_width=True)

        vis_scatter_df = vis_df.dropna()
        vis_scatter_df = vis_scatter_df.reset_index(drop=True)
        vis_scatter_df["index"] = np.arange(len(vis_scatter_df))
        fig_pts = px.scatter(vis_scatter_df, x="index", y=col_out, color="outlier", title=f"Puncte si outlieri - {col_out}")
        st.plotly_chart(fig_pts, use_container_width=True)

with tabs[5]:
    st.header("ML")

    base = filtered if "filtered" in locals() else df

    st.subheader("Problem Setup")

    all_cols = list(base.columns)
    if len(all_cols) < 2:
        st.warning("Datasetul trebuie sa aiba cel putin 2 coloane.")
        st.stop()

    target_col = st.selectbox("Selecteaza coloana tinta (target)", all_cols)

    remaining_cols = [c for c in all_cols if c != target_col]

    mode = st.radio(
        "Cum vrei sa alegi feature-urile?",
        ["Select all (fara target)", "Alege manual", "Select all si exclude coloane"],
        horizontal=True
    )

    if mode == "Select all (fara target)":
        feature_cols = remaining_cols
    elif mode == "Alege manual":
        feature_cols = st.multiselect("Selecteaza feature-uri", remaining_cols, default=remaining_cols)
    else:
        exclude_cols = st.multiselect("Exclude coloane", remaining_cols, default=[])
        feature_cols = [c for c in remaining_cols if c not in exclude_cols]

    feature_cols = [c for c in feature_cols if c != target_col]

    if len(feature_cols) == 0:
        st.error("Trebuie sa selectezi cel putin un feature.")
        st.stop()

    X = base[feature_cols].copy()
    y = base[target_col].copy()

    st.subheader("Preview inainte de preprocesare")
    st.dataframe(pd.concat([X, y.rename("target")], axis=1).head(20), use_container_width=True)

    st.divider()
    st.subheader("Preprocesare (Pipeline)")

    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    c1, c2, c3 = st.columns(3)
    c1.metric("Randuri", f"{X.shape[0]}")
    c2.metric("Feature-uri", f"{X.shape[1]}")
    c3.metric("Numeric / Categoric", f"{len(numeric_cols)} / {len(categorical_cols)}")

    with st.expander("Optiuni preprocesare", expanded=True):
        impute_method = st.selectbox("Metoda imputare", ["mean", "median", "most_frequent"], index=0)
        scaler_choice = st.selectbox("Scalare", ["StandardScaler", "MinMaxScaler", "Fara"], index=0)

        opt1, opt2 = st.columns(2)
        with opt1:
            use_outliers = st.checkbox("Eliminare outlieri (IQR, doar pe numeric)", value=False)
        with opt2:
            use_selectk = st.checkbox("Selectie features (SelectKBest)", value=False)

        if use_outliers:
            iqr_factor = st.slider("IQR factor", 1.0, 3.0, 1.5, 0.1)

        if use_selectk:
            k_value = st.slider("K (numar features dupa transformari)", 5, 200, 30)

        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        random_state = st.number_input("Random state", min_value=0, max_value=999999, value=42, step=1)

    X_work = X.copy()
    y_work = y.copy()

    if use_outliers and numeric_cols:
        mask_all = pd.Series(True, index=X_work.index)
        for col in numeric_cols:
            s = pd.to_numeric(X_work[col], errors="coerce")
            s_nonnull = s.dropna()
            if s_nonnull.empty:
                continue
            q1 = s_nonnull.quantile(0.25)
            q3 = s_nonnull.quantile(0.75)
            iqr = q3 - q1
            if pd.isna(iqr) or iqr == 0:
                continue
            lower = q1 - iqr_factor * iqr
            upper = q3 + iqr_factor * iqr
            mask_col = s.isna() | ((s >= lower) & (s <= upper))
            mask_all = mask_all & mask_col
        before = len(X_work)
        X_work = X_work[mask_all]
        y_work = y_work.loc[X_work.index]
        after = len(X_work)
        st.info(f"Outlier removal activ: randuri inainte {before}, dupa {after}, diferenta {after - before}")

    problem_type = "regression"
    y_nonnull = y_work.dropna()
    if y_nonnull.empty:
        st.error("Target are doar valori lipsa.")
        st.stop()

    if pd.api.types.is_numeric_dtype(y_nonnull):
        uniq = y_nonnull.nunique(dropna=True)
        if uniq <= 20:
            problem_type = "classification"
        else:
            problem_type = "regression"
    else:
        problem_type = "classification"

    X_train, X_test, y_train, y_test = train_test_split(
        X_work, y_work, test_size=test_size, random_state=int(random_state),
        stratify=y_work if problem_type == "classification" else None
    )

    if impute_method in ["mean", "median"] and not numeric_cols:
        impute_method_numeric = "most_frequent"
    else:
        impute_method_numeric = impute_method

    if scaler_choice == "StandardScaler":
        scaler = StandardScaler()
    elif scaler_choice == "MinMaxScaler":
        scaler = MinMaxScaler()
    else:
        scaler = "passthrough"

    num_steps = [("imputer", SimpleImputer(strategy=impute_method_numeric))]
    if scaler != "passthrough":
        num_steps.append(("scaler", scaler))
    numeric_transformer = Pipeline(steps=num_steps)

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", cat_transformer, categorical_cols)
        ],
        remainder="drop"
    )

    selector = None
    if use_selectk:
        if problem_type == "classification":
            score_func = f_classif
        else:
            score_func = f_regression

        Xt = preprocessor.fit_transform(X_train, y_train)
        n_features_after = Xt.shape[1]
        k_final = int(k_value)
        if k_final <= 0:
            k_final = "all"
        if isinstance(k_final, int) and k_final > n_features_after:
            k_final = "all"
        selector = SelectKBest(score_func=score_func, k=k_final)

        pipeline = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("selectk", selector)
        ])
    else:
        pipeline = Pipeline(steps=[
            ("preprocess", preprocessor)
        ])

    st.subheader("Rezumat pipeline")
    st.write("Problem type:", problem_type)
    st.write("Numeric cols:", numeric_cols)
    st.write("Categorical cols:", categorical_cols)
    st.write("Imputare:", impute_method)
    st.write("Scalare:", scaler_choice)
    st.write("Outlier removal:", "On" if use_outliers else "Off")
    st.write("SelectKBest:", "On" if use_selectk else "Off")

    st.divider()
    st.subheader("Split train/test")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train rows", f"{len(X_train)}")
    c2.metric("Test rows", f"{len(X_test)}")
    c3.metric("Train cols", f"{X_train.shape[1]}")
    c4.metric("Test cols", f"{X_test.shape[1]}")

    st.session_state["ml_setup"] = {
        "base_is_filtered": True if "filtered" in locals() else False,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "problem_type": problem_type,
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }

    st.success("Pipeline configurat si salvat. In pasul urmator vom antrena si compara 2-3 algoritmi ML.")
    st.subheader("Preview dupa preprocesare")

    pp = preprocessor.fit(X_train, y_train)
    Xt_train = pp.transform(X_train)

    n_rows_show = min(20, Xt_train.shape[0])

    if hasattr(Xt_train, "toarray"):
        Xt_dense = Xt_train[:n_rows_show].toarray()
    else:
        Xt_dense = np.array(Xt_train[:n_rows_show])

    st.write(f"Shape dupa preprocesare (train): {Xt_train.shape[0]} x {Xt_train.shape[1]}")

    try:
        feature_names = pp.get_feature_names_out()
        cols_show = list(feature_names[:min(60, len(feature_names))])
        df_show = pd.DataFrame(Xt_dense[:, :len(cols_show)], columns=cols_show)
        st.dataframe(df_show, use_container_width=True)
    except Exception:
        df_show = pd.DataFrame(Xt_dense[:, :min(60, Xt_dense.shape[1])])
        st.dataframe(df_show, use_container_width=True)

