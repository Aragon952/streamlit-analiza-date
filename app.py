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
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve,
    mean_absolute_error, mean_squared_error, r2_score
)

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

    y_numeric = pd.to_numeric(y_work, errors="coerce") if pd.api.types.is_numeric_dtype(y_work) else None
    y_nonnull = y_work.dropna()
    if y_nonnull.empty:
        st.error("Target are doar valori lipsa.")
        st.stop()

    problem_type = "regression"
    if pd.api.types.is_numeric_dtype(y_nonnull):
        uniq = y_nonnull.nunique(dropna=True)
        if uniq <= 20:
            problem_type = "classification"
        else:
            problem_type = "regression"
    else:
        problem_type = "classification"

    keep = y_work.notna()
    X_work = X_work[keep]
    y_work = y_work[keep]

    if use_outliers and numeric_cols and len(X_work) > 0:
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

    if len(X_work) < 10:
        st.warning("Prea putine randuri pentru ML dupa curatare/filtrare.")
        st.stop()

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

    if problem_type == "classification":
        strat = y_work
        if strat.nunique(dropna=True) < 2:
            st.error("Pentru clasificare ai nevoie de cel putin 2 clase in target.")
            st.stop()
    else:
        strat = None

    X_train, X_test, y_train, y_test = train_test_split(
        X_work, y_work,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=strat
    )

    if use_selectk:
        score_func = f_classif if problem_type == "classification" else f_regression
        Xt_temp = preprocessor.fit_transform(X_train, y_train)
        n_features_after = Xt_temp.shape[1]
        k_final = int(k_value)
        if k_final > n_features_after:
            k_final = "all"
        if k_final <= 0:
            k_final = "all"
        preprocess_pipeline = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("selectk", SelectKBest(score_func=score_func, k=k_final))
        ])
    else:
        preprocess_pipeline = Pipeline(steps=[
            ("preprocess", preprocessor)
        ])

    st.subheader("Preview dupa preprocesare (train)")
    pp_fit = preprocess_pipeline.fit(X_train, y_train)
    Xt_train = pp_fit.transform(X_train)
    st.write(f"Shape dupa preprocesare (train): {Xt_train.shape[0]} x {Xt_train.shape[1]}")

    n_rows_show = min(20, Xt_train.shape[0])
    if hasattr(Xt_train, "toarray"):
        Xt_dense = Xt_train[:n_rows_show].toarray()
    else:
        Xt_dense = np.array(Xt_train[:n_rows_show])

    try:
        feat_names = pp_fit.named_steps["preprocess"].get_feature_names_out()
        cols_show = list(feat_names[:min(60, len(feat_names))])
        df_show = pd.DataFrame(Xt_dense[:, :len(cols_show)], columns=cols_show)
        st.dataframe(df_show, use_container_width=True)
    except Exception:
        st.dataframe(pd.DataFrame(Xt_dense[:, :min(60, Xt_dense.shape[1])]), use_container_width=True)

    st.divider()
    st.subheader("Models")

    if problem_type == "classification":
        available_models = ["Logistic Regression", "Random Forest", "SVM (SVC)", "KNN", "Gradient Boosting"]
        default_models = ["Logistic Regression", "Random Forest"]
        avg_mode = st.selectbox("Averaging pentru Precision/Recall/F1", ["macro", "weighted"], index=1)
        best_metric = st.selectbox("Metrica pentru best model", ["accuracy", "f1", "roc_auc"], index=1)
    else:
        available_models = ["Linear Regression", "Ridge", "Lasso", "Random Forest", "SVR", "KNN", "Gradient Boosting"]
        default_models = ["Ridge", "Random Forest"]
        best_metric = st.selectbox("Metrica pentru best model", ["rmse", "mae", "r2"], index=0)

    selected_models = st.multiselect("Selecteaza algoritmii", available_models, default=[m for m in default_models if m in available_models])

    model_params = {}

    if "Logistic Regression" in selected_models:
        with st.expander("Logistic Regression parametri", expanded=False):
            c = st.number_input("C (inverse regularization)", min_value=0.0001, max_value=1000.0, value=1.0, step=0.1, key="lr_c")
            max_iter = st.slider("max_iter", 100, 5000, 1000, 100, key="lr_max_iter")
            penalty = st.selectbox("penalty", ["l2", "l1"], index=0, key="lr_penalty")
            solver = "liblinear" if penalty == "l1" else "lbfgs"
            model_params["Logistic Regression"] = {"C": float(c), "max_iter": int(max_iter), "penalty": penalty, "solver": solver}

    if "Random Forest" in selected_models:
        with st.expander("Random Forest parametri", expanded=False):
            n_estimators = st.slider("n_estimators", 50, 500, 200, 50, key="rf_n")
            max_depth = st.slider("max_depth", 0, 50, 0, 1, key="rf_depth")
            min_samples_split = st.slider("min_samples_split", 2, 20, 2, 1, key="rf_mss")
            model_params["Random Forest"] = {"n_estimators": int(n_estimators), "max_depth": (None if max_depth == 0 else int(max_depth)), "min_samples_split": int(min_samples_split)}

    if "SVM (SVC)" in selected_models:
        with st.expander("SVM (SVC) parametri", expanded=False):
            c = st.number_input("C", min_value=0.0001, max_value=1000.0, value=1.0, step=0.1, key="svc_c")
            kernel = st.selectbox("kernel", ["rbf", "linear", "poly"], index=0, key="svc_kernel")
            gamma = st.selectbox("gamma", ["scale", "auto"], index=0, key="svc_gamma")
            model_params["SVM (SVC)"] = {"C": float(c), "kernel": kernel, "gamma": gamma, "probability": True}

    if "KNN" in selected_models:
        with st.expander("KNN parametri", expanded=False):
            n_neighbors = st.slider("n_neighbors", 1, 50, 7, 1, key="knn_k")
            weights = st.selectbox("weights", ["uniform", "distance"], index=0, key="knn_w")
            p = st.selectbox("p (1=manhattan, 2=euclidean)", [1, 2], index=1, key="knn_p")
            model_params["KNN"] = {"n_neighbors": int(n_neighbors), "weights": weights, "p": int(p)}

    if "Gradient Boosting" in selected_models:
        with st.expander("Gradient Boosting parametri", expanded=False):
            n_estimators = st.slider("n_estimators", 50, 500, 200, 50, key="gb_n")
            learning_rate = st.number_input("learning_rate", min_value=0.001, max_value=1.0, value=0.1, step=0.01, key="gb_lr")
            max_depth = st.slider("max_depth", 1, 10, 3, 1, key="gb_depth")
            model_params["Gradient Boosting"] = {"n_estimators": int(n_estimators), "learning_rate": float(learning_rate), "max_depth": int(max_depth)}

    if "Linear Regression" in selected_models:
        with st.expander("Linear Regression parametri", expanded=False):
            fit_intercept = st.checkbox("fit_intercept", value=True, key="lin_fit")
            model_params["Linear Regression"] = {"fit_intercept": bool(fit_intercept)}

    if "Ridge" in selected_models:
        with st.expander("Ridge parametri", expanded=False):
            alpha = st.number_input("alpha", min_value=0.0, max_value=1000.0, value=1.0, step=0.5, key="ridge_a")
            fit_intercept = st.checkbox("fit_intercept", value=True, key="ridge_fit")
            model_params["Ridge"] = {"alpha": float(alpha), "fit_intercept": bool(fit_intercept)}

    if "Lasso" in selected_models:
        with st.expander("Lasso parametri", expanded=False):
            alpha = st.number_input("alpha", min_value=0.0, max_value=10.0, value=0.1, step=0.05, key="lasso_a")
            max_iter = st.slider("max_iter", 1000, 20000, 5000, 500, key="lasso_it")
            model_params["Lasso"] = {"alpha": float(alpha), "max_iter": int(max_iter)}

    if "SVR" in selected_models:
        with st.expander("SVR parametri", expanded=False):
            c = st.number_input("C", min_value=0.0001, max_value=1000.0, value=10.0, step=1.0, key="svr_c")
            epsilon = st.number_input("epsilon", min_value=0.0, max_value=10.0, value=0.1, step=0.05, key="svr_eps")
            kernel = st.selectbox("kernel", ["rbf", "linear", "poly"], index=0, key="svr_kernel")
            model_params["SVR"] = {"C": float(c), "epsilon": float(epsilon), "kernel": kernel}

    train_btn = st.button("Train models", type="primary", disabled=(len(selected_models) < 1))

    results = []
    trained = {}

    def build_estimator(name):
        p = model_params.get(name, {})
        if problem_type == "classification":
            if name == "Logistic Regression":
                return LogisticRegression(C=p["C"], max_iter=p["max_iter"], penalty=p["penalty"], solver=p["solver"])
            if name == "Random Forest":
                return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_split=p["min_samples_split"], random_state=int(random_state))
            if name == "SVM (SVC)":
                return SVC(C=p["C"], kernel=p["kernel"], gamma=p["gamma"], probability=True, random_state=int(random_state))
            if name == "KNN":
                return KNeighborsClassifier(n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"])
            if name == "Gradient Boosting":
                return GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"], random_state=int(random_state))
        else:
            if name == "Linear Regression":
                return LinearRegression(fit_intercept=p["fit_intercept"])
            if name == "Ridge":
                return Ridge(alpha=p["alpha"], fit_intercept=p["fit_intercept"], random_state=int(random_state))
            if name == "Lasso":
                return Lasso(alpha=p["alpha"], max_iter=p["max_iter"], random_state=int(random_state))
            if name == "Random Forest":
                return RandomForestRegressor(n_estimators=model_params["Random Forest"]["n_estimators"], max_depth=model_params["Random Forest"]["max_depth"], min_samples_split=model_params["Random Forest"]["min_samples_split"], random_state=int(random_state))
            if name == "SVR":
                return SVR(C=p["C"], epsilon=p["epsilon"], kernel=p["kernel"])
            if name == "KNN":
                return KNeighborsRegressor(n_neighbors=model_params["KNN"]["n_neighbors"], weights=model_params["KNN"]["weights"], p=model_params["KNN"]["p"])
            if name == "Gradient Boosting":
                return GradientBoostingRegressor(n_estimators=model_params["Gradient Boosting"]["n_estimators"], learning_rate=model_params["Gradient Boosting"]["learning_rate"], max_depth=model_params["Gradient Boosting"]["max_depth"], random_state=int(random_state))
        return None

    def eval_classification(y_true, y_pred, y_score=None):
        acc = accuracy_score(y_true, y_pred)
        pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=avg_mode, zero_division=0)
        out = {"accuracy": float(acc), "precision": float(pr), "recall": float(rc), "f1": float(f1)}
        rocauc = None
        if y_score is not None:
            uniq = pd.Series(y_true).nunique(dropna=True)
            if uniq == 2:
                try:
                    rocauc = roc_auc_score(y_true, y_score)
                except Exception:
                    rocauc = None
        out["roc_auc"] = float(rocauc) if rocauc is not None else np.nan
        return out

    def eval_regression(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_true, y_pred)
        return {"mae": float(mae), "mse": float(mse), "rmse": float(rmse), "r2": float(r2)}

    if train_btn:
        if len(selected_models) < 1:
            st.error("Selecteaza cel putin un model.")
        else:
            for name in selected_models:
                est = build_estimator(name)
                if est is None:
                    continue

                full = Pipeline(steps=[
                    ("prep", preprocess_pipeline),
                    ("model", est)
                ])

                try:
                    full.fit(X_train, y_train)
                except Exception as e:
                    results.append({"model": name, "error": str(e)})
                    continue

                try:
                    y_pred = full.predict(X_test)
                except Exception as e:
                    results.append({"model": name, "error": str(e)})
                    continue

                if problem_type == "classification":
                    y_score = None
                    uniq = pd.Series(y_test).nunique(dropna=True)
                    if uniq == 2:
                        try:
                            if hasattr(full.named_steps["model"], "predict_proba"):
                                y_score = full.predict_proba(X_test)[:, 1]
                            elif hasattr(full.named_steps["model"], "decision_function"):
                                y_score = full.decision_function(X_test)
                        except Exception:
                            y_score = None
                    met = eval_classification(y_test, y_pred, y_score=y_score)
                    row = {"model": name, **met}
                    trained[name] = {"pipeline": full, "y_pred": y_pred, "y_score": y_score}
                    results.append(row)
                else:
                    met = eval_regression(y_test, y_pred)
                    row = {"model": name, **met}
                    trained[name] = {"pipeline": full, "y_pred": y_pred}
                    results.append(row)

            st.session_state["ml_trained"] = {
                "problem_type": problem_type,
                "target_col": target_col,
                "feature_cols": feature_cols,
                "numeric_cols": numeric_cols,
                "categorical_cols": categorical_cols,
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "models": trained,
                "results": results
            }

    st.divider()
    st.subheader("Evaluare si comparatie (test)")

    if "ml_trained" not in st.session_state or not st.session_state["ml_trained"].get("results"):
        st.info("Antreneaza modelele pentru a vedea rezultatele.")
        st.stop()

    res = st.session_state["ml_trained"]["results"]
    res_df = pd.DataFrame(res)

    if "error" in res_df.columns:
        err_rows = res_df[res_df["error"].notna()] if res_df["error"].notna().any() else pd.DataFrame()
        ok_rows = res_df[res_df.get("error").isna()] if "error" in res_df.columns else res_df
    else:
        err_rows = pd.DataFrame()
        ok_rows = res_df

    if not err_rows.empty:
        st.warning("Unele modele au esuat la antrenare/predictie:")
        st.dataframe(err_rows[["model", "error"]], use_container_width=True)

    if ok_rows.empty:
        st.error("Nu exista modele antrenate cu succes.")
        st.stop()

    st.subheader("Tabel comparativ")
    st.dataframe(ok_rows, use_container_width=True)

    if problem_type == "classification":
        metric_to_opt = best_metric
        higher_is_better = True
    else:
        metric_to_opt = best_metric
        higher_is_better = True if metric_to_opt == "r2" else False

    ok_rows_num = ok_rows.copy()
    if metric_to_opt not in ok_rows_num.columns:
        st.warning("Metrica aleasa nu exista in rezultate.")
        st.stop()

    ok_rows_num = ok_rows_num.dropna(subset=[metric_to_opt])
    if ok_rows_num.empty:
        st.warning("Nu se poate selecta best model (metrica lipsa).")
        st.stop()

    if higher_is_better:
        best_row = ok_rows_num.sort_values(metric_to_opt, ascending=False).iloc[0]
    else:
        best_row = ok_rows_num.sort_values(metric_to_opt, ascending=True).iloc[0]

    best_model_name = best_row["model"]
    st.success(f"Best model (dupa {metric_to_opt}): {best_model_name}")

    st.subheader("Detalii pentru un model")
    model_names_ok = ok_rows_num["model"].tolist()
    chosen_model = st.selectbox("Selecteaza model pentru detalii", model_names_ok, index=model_names_ok.index(best_model_name) if best_model_name in model_names_ok else 0)

    trained_models = st.session_state["ml_trained"]["models"]
    y_test = st.session_state["ml_trained"]["y_test"]
    y_pred = trained_models[chosen_model]["y_pred"]

    if problem_type == "classification":
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(cm, text_auto=True, title=f"Confusion Matrix - {chosen_model}")
        st.plotly_chart(fig_cm, use_container_width=True)

        uniq = pd.Series(y_test).nunique(dropna=True)
        y_score = trained_models[chosen_model].get("y_score", None)

        if uniq == 2 and y_score is not None and (best_metric in ["roc_auc"] or True):
            try:
                auc = roc_auc_score(y_test, y_score)
                fpr, tpr, _ = roc_curve(y_test, y_score)
                roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
                st.metric("ROC-AUC", f"{auc:.4f}")
                fig_roc = px.line(roc_df, x="fpr", y="tpr", title=f"ROC curve - {chosen_model}")
                st.plotly_chart(fig_roc, use_container_width=True)
            except Exception:
                st.info("ROC-AUC indisponibil pentru acest model/date.")
        else:
            st.info("ROC-AUC este disponibil doar pentru clasificare binara si daca modelul poate produce scoruri (probabilitati).")

    else:
        pred_df = pd.DataFrame({"y_true": y_test.values, "y_pred": pd.Series(y_pred).values})
        fig_sc = px.scatter(pred_df, x="y_true", y="y_pred", title=f"Predicted vs True - {chosen_model}")
        st.plotly_chart(fig_sc, use_container_width=True)


