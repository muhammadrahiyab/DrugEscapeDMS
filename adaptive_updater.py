import os
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from datetime import datetime, timezone
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

VALID_AAS = set('ACDEFGHIKLMNPQRSTVWY')

def quality_gate_filter(submission_df: pd.DataFrame, feature_cols: list) -> tuple[pd.DataFrame, dict]:
    """
    Automated Biophysical & Statistical Quality Gate ('Immune System').
    Filters out NaNs, invalid amino acids, unphysical structural metrics, and contradictory duplicate labels.
    """
    initial_rows = len(submission_df)
    df = submission_df.copy()
    reasons = {'missing_or_nan': 0, 'invalid_aa_or_label': 0, 'unphysical_geometry': 0, 'contradictory_duplicates': 0}

    required_cols = set(feature_cols + ['target_id', 'mutation', 'wt_aa', 'mut_aa', 'escape_label'])
    if not required_cols.issubset(set(df.columns)):
        missing = list(required_cols - set(df.columns))
        return pd.DataFrame(), {'accepted': 0, 'rejected': initial_rows, 'error': f'Missing columns: {missing}'}

    # 1. Drop NaNs / Infs
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=list(required_cols))
    reasons['missing_or_nan'] = before - len(df)

    # 2. Validate amino acids and binary escape_label
    before = len(df)
    valid_mask = (
        df['wt_aa'].isin(VALID_AAS)
        & df['mut_aa'].isin(VALID_AAS)
        & (df['wt_aa'] != df['mut_aa'])
        & df['escape_label'].isin([0, 1])
    )
    df = df[valid_mask]
    reasons['invalid_aa_or_label'] = before - len(df)

    # 3. Physical sanity bounds on ligand distance and SASA
    before = len(df)
    phys_mask = (
        (df['min_dist_to_ligand'] >= 0.8)
        & (df['min_dist_to_ligand'] <= 150.0)
        & (df['wt_rel_sasa'] >= 0.0)
        & (df['wt_rel_sasa'] <= 1.0)
    )
    df = df[phys_mask]
    reasons['unphysical_geometry'] = before - len(df)

    # 4. Remove contradictory duplicate (target_id, mutation) entries with conflicting labels
    before = len(df)
    label_nunique = df.groupby(['target_id', 'mutation'])['escape_label'].transform('nunique')
    df = df[label_nunique == 1].drop_duplicates(subset=['target_id', 'mutation'], keep='first')
    reasons['contradictory_duplicates'] = before - len(df)

    report = {
        'initial_rows': initial_rows,
        'accepted_rows': len(df),
        'rejected_rows': initial_rows - len(df),
        'rejection_breakdown': reasons
    }
    return df, report

def incremental_adaptive_update(
    gold_df: pd.DataFrame,
    community_df: pd.DataFrame,
    bundle_path: str,
    output_bundle_path: str,
    community_weight: float = 0.5,
    retention_threshold: float = 0.99
) -> dict:
    """
    Confidence-weighted incremental learning with LOPO regression guard.
    """
    bundle = joblib.load(bundle_path)
    feature_cols = bundle['feature_cols']
    baseline_auc = float(np.mean([r['hybrid_v2_roc_auc'] for r in bundle['lopo_summary']]))

    clean_comm, gate_report = quality_gate_filter(community_df, feature_cols)
    if len(clean_comm) == 0:
        return {'status': 'NO_VALID_DATA', 'gate_report': gate_report}

    gold_copy = gold_df.copy()
    gold_copy['sample_weight'] = 1.0
    clean_comm = clean_comm.copy()
    clean_comm['sample_weight'] = community_weight

    combined = pd.concat([gold_copy, clean_comm], ignore_index=True)
    combined = combined.drop_duplicates(subset=['target_id', 'mutation'], keep='first')

    # Verify LOPO regression guard across gold-standard benchmark folds
    lopo_aucs = []
    for held_out in gold_copy['target_id'].unique():
        tr = combined[combined['target_id'] != held_out]
        te = gold_copy[gold_copy['target_id'] == held_out]

        X_tr, y_tr, w_tr = tr[feature_cols], tr['escape_label'].values, tr['sample_weight'].values
        X_te, y_te = te[feature_cols], te['escape_label'].values
        pos_w = float(np.sqrt(np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1))))

        m_xgb = xgb.XGBClassifier(
            n_estimators=140, max_depth=2, learning_rate=0.03, subsample=0.75,
            colsample_bytree=0.75, min_child_weight=5, reg_alpha=2.0, reg_lambda=5.0,
            scale_pos_weight=pos_w, eval_metric='logloss', random_state=42, n_jobs=-1
        )
        m_lgb = lgb.LGBMClassifier(
            n_estimators=140, max_depth=2, num_leaves=4, learning_rate=0.03, subsample=0.75,
            colsample_bytree=0.75, min_child_samples=15, reg_alpha=2.0, reg_lambda=5.0,
            scale_pos_weight=pos_w, random_state=42, verbose=-1, n_jobs=-1
        )
        m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, class_weight='balanced', max_iter=500, random_state=42))

        m_xgb.fit(X_tr, y_tr, sample_weight=w_tr)
        m_lgb.fit(X_tr, y_tr, sample_weight=w_tr)
        m_lr.fit(X_tr, y_tr, logisticregression__sample_weight=w_tr)

        p_ens = (m_xgb.predict_proba(X_te)[:, 1] + m_lgb.predict_proba(X_te)[:, 1] + m_lr.predict_proba(X_te)[:, 1]) / 3.0
        lopo_aucs.append(roc_auc_score(y_te, p_ens))

    new_mean_auc = float(np.mean(lopo_aucs))
    if new_mean_auc < baseline_auc * retention_threshold:
        return {
            'status': 'ROLLED_BACK_REGRESSION_GUARD',
            'baseline_lopo_auc': round(baseline_auc, 4),
            'candidate_lopo_auc': round(new_mean_auc, 4),
            'gate_report': gate_report
        }

    # Fit updated production ensemble on full combined dataset
    X_all, y_all, w_all = combined[feature_cols], combined['escape_label'].values, combined['sample_weight'].values
    full_pos_w = float(np.sqrt(np.sum(y_all == 0) / max(1, np.sum(y_all == 1))))

    prod_xgb = xgb.XGBClassifier(
        n_estimators=140, max_depth=2, learning_rate=0.03, subsample=0.75,
        colsample_bytree=0.75, min_child_weight=5, reg_alpha=2.0, reg_lambda=5.0,
        scale_pos_weight=full_pos_w, eval_metric='logloss', random_state=42, n_jobs=-1
    ).fit(X_all, y_all, sample_weight=w_all)

    prod_lgb = lgb.LGBMClassifier(
        n_estimators=140, max_depth=2, num_leaves=4, learning_rate=0.03, subsample=0.75,
        colsample_bytree=0.75, min_child_samples=15, reg_alpha=2.0, reg_lambda=5.0,
        scale_pos_weight=full_pos_w, random_state=42, verbose=-1, n_jobs=-1
    ).fit(X_all, y_all, sample_weight=w_all)

    prod_lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.25, class_weight='balanced', max_iter=500, random_state=42)
    ).fit(X_all, y_all, logisticregression__sample_weight=w_all)

    new_bundle = {
        'model_version': 'v2.1.0-adaptive',
        'trained_utc': datetime.now(timezone.utc).isoformat(),
        'feature_cols': feature_cols,
        'models': {'xgb': prod_xgb, 'lgb': prod_lgb, 'lr': prod_lr},
        'lopo_mean_roc_auc': round(new_mean_auc, 4),
        'community_samples_integrated': int(len(clean_comm))
    }
    joblib.dump(new_bundle, output_bundle_path)

    return {
        'status': 'COMMITTED_NEW_VERSION',
        'new_version': 'v2.1.0-adaptive',
        'baseline_lopo_auc': round(baseline_auc, 4),
        'updated_lopo_auc': round(new_mean_auc, 4),
        'gate_report': gate_report,
        'output_bundle': output_bundle_path
    }
