import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def model_tables(final_model, X_best, y, cv, optimize_metric, p_value_threshold, n_splits, random_state):
    best_features = list(X_best.columns)
    params = final_model.params

    bse = final_model.bse

    tvals = final_model.tvalues

    pvals = final_model.pvalues

    conf_int = final_model.conf_int(alpha=0.05)
    conf_int.columns = ['ci_low', 'ci_high']



    coef_df = pd.DataFrame({
        'term': params.index,
        'coef': params.values,
        'std_err': bse.values,
        't_value': tvals.values,
        'p_value': pvals.values
    }).merge(conf_int, left_on='term', right_index=True, how='left')


    coef_df['is_const'] = (coef_df['term'] == 'const')



    y_std = float(pd.Series(y).std(ddof=1))
    X_std = X_best.std(ddof=1)


    coef_df['standardized_coef'] = np.nan

    for name in X_best.columns:

        beta_j = float(params.get(name, np.nan))
        xj_std = float(X_std.get(name, np.nan))
        coef_df.loc[coef_df['term'] == name, 'standardized_coef'] = beta_j * (xj_std / y_std) if (y_std > 0 and pd.notna(xj_std)) else np.nan



    vif_vals = []
    for j, name in enumerate(X_best.columns):
        try:
            vif_vals.append(variance_inflation_factor(X_best.values, j))
        except Exception:
            vif_vals.append(np.nan)

    vif_df = pd.DataFrame({'term': X_best.columns, 'VIF': vif_vals})
    coef_df = coef_df.merge(vif_df, on='term', how='left')



    stars = []
    sig_flag = []
    for p in coef_df['p_value']:
        if pd.isna(p):
            stars.append('')
            sig_flag.append(False)
        elif p <= 0.001:
            stars.append('***')
            sig_flag.append(True)
        elif p <= 0.01:
            stars.append('**')
            sig_flag.append(True)
        elif p <= 0.05:
            stars.append('*')
            sig_flag.append(True)
        else:
            stars.append('')
            sig_flag.append(False)
    coef_df['signif_stars'] = stars
    coef_df['significant_leq_threshold'] = (coef_df['p_value'] <= p_value_threshold).astype(object)
    coef_df.loc[coef_df['is_const'], 'significant_leq_threshold'] = np.nan


    coef_df = coef_df[['term', 'coef', 'std_err', 't_value', 'p_value', 'signif_stars',
                       'ci_low', 'ci_high', 'standardized_coef', 'VIF', 'is_const', 'significant_leq_threshold']]



    n_obs = int(final_model.nobs)
    n_params = int(len(final_model.params))
    df_model = float(final_model.df_model)
    df_resid = float(final_model.df_resid)
    r2_train = float(final_model.rsquared)
    adj_r2_train = float(final_model.rsquared_adj)
    aic = float(final_model.aic)
    bic = float(final_model.bic)
    fvalue = float(getattr(final_model, 'fvalue', np.nan))
    f_pvalue = float(getattr(final_model, 'f_pvalue', np.nan))
    llf = float(getattr(final_model, 'llf', np.nan))
    dw_stat = float(sm.stats.stattools.durbin_watson(final_model.resid))
    cond_no = float(np.linalg.cond(final_model.model.exog))
    sigma_resid = float(np.sqrt(final_model.mse_resid))




    cv_main_mean = cv['score']
    cv_rmse_mean = cv['rmse']
    cv_metric_name = 'MAPE (%)' if optimize_metric == 'mape' else 'R^2'
    model_df = pd.DataFrame([{
        'n_obs': n_obs,
        'n_params': n_params,
        'df_model': df_model,
        'df_resid': df_resid,
        'R2_train': r2_train,
        'Adj_R2_train': adj_r2_train,
        'AIC': aic,
        'BIC': bic,
        'F_stat': fvalue,
        'F_pvalue': f_pvalue,
        'LogLik': llf,
        'DW': dw_stat,
        'CondNumber': cond_no,
        'Sigma_resid': sigma_resid,
        'CV_metric_name': cv_metric_name,
        'CV_metric_mean': cv_main_mean,
        'CV_RMSE_mean': cv_rmse_mean,
        'optimize_metric': optimize_metric,
        'p_value_threshold': float(p_value_threshold),
        'n_splits': int(n_splits),
        'random_state': int(random_state),
        'selected_features_count': len(best_features),
        'selected_features': ';'.join(list(best_features))
    }])



    return coef_df, model_df
