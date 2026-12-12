import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import ndcg_score
from sklearn.model_selection import ParameterSampler

def convert_to_rank(y):
    # Convert the target variable to ranks for ranking models
    y_values = np.asarray(y).reshape(-1)
    label_values = np.sort(np.unique(y_values))
    y_rank = np.searchsorted(label_values, y_values).astype(int)
    return y_rank

def prepare_season_groups(X, y):
    season_groups = X.groupby('season', sort=True).indices
    row_order = np.concatenate(list(season_groups.values()))
    group_sizes = [len(indices) for indices in season_groups.values()]
    ordered_seasons = X.iloc[row_order]['season'].to_numpy()
    ordered_targets = np.asarray(y).reshape(-1)[row_order]
    ranked_targets = pd.DataFrame({
        'season': ordered_seasons,
        'target': ordered_targets
    }).groupby('season', sort=False)['target'].transform(convert_to_rank)
    return X.iloc[row_order], ranked_targets.to_numpy(), group_sizes

def _mean_ndcg_at_10(y_ranked, predictions, group_sizes):
    season_ndcg_scores = []
    start = 0
    for group_size in group_sizes:
        end = start + group_size
        season_ndcg_scores.append(ndcg_score(
            [y_ranked[start:end]],
            [predictions[start:end]],
            k=10
        ))
        start = end
    return np.mean(season_ndcg_scores)

def _make_ranker(params, label_gain):
    return lgb.LGBMRanker(
        objective='lambdarank',
        metric='ndcg',
        random_state=42,
        verbosity=-1,
        label_gain=label_gain,
        **params
    )

def _tune_ranker_params(X_train, y_train_rank, rank_feature_cols):
    seasons = X_train['season'].to_numpy()
    season_order = sorted(np.unique(seasons))
    if len(season_order) < 2:
        raise ValueError("At least two seasons are required to tune the ranker")
    folds = [
        (
            np.flatnonzero(np.isin(seasons, season_order[:val_index])),
            np.flatnonzero(seasons == season_order[val_index])
        )
        for val_index in range(1, len(season_order))
    ]

    parameter_space = {
        'n_estimators': [100, 200, 400],
        'learning_rate': [0.03, 0.05, 0.1],
        'num_leaves': [7, 15, 31],
        'reg_alpha': [0.0, 0.1, 1.0],
        'reg_lambda': [0.0, 0.1, 1.0]
    }
    candidates = [{
        'n_estimators': 200,
        'learning_rate': 0.05,
        'num_leaves': 15,
        'reg_alpha': 0.0,
        'reg_lambda': 0.0
    }]
    candidates.extend(
        params for params in ParameterSampler(
            parameter_space, n_iter=8, random_state=42
        )
        if params not in candidates
    )

    best_params = None
    best_score = -np.inf
    for params in candidates:
        fold_scores = []
        for train_indices, val_indices in folds:
            X_fold_train, y_fold_train, train_groups = prepare_season_groups(
                X_train.iloc[train_indices], y_train_rank[train_indices]
            )
            X_fold_val, y_fold_val, val_groups = prepare_season_groups(
                X_train.iloc[val_indices], y_train_rank[val_indices]
            )
            label_gain = list(range(
                max(y_fold_train.max(), y_fold_val.max()) + 1
            ))
            fold_ranker = _make_ranker(params, label_gain)
            fold_ranker.fit(
                X_fold_train[rank_feature_cols],
                y_fold_train,
                group=train_groups
            )
            fold_predictions = fold_ranker.predict(
                X_fold_val[rank_feature_cols]
            )
            fold_scores.append(_mean_ndcg_at_10(
                y_fold_val, fold_predictions, val_groups
            ))

        mean_score = np.mean(fold_scores)
        if mean_score > best_score:
            best_params = params
            best_score = mean_score

    print(f"Best ranker parameters: {best_params} (CV NDCG@10: {best_score:.4f})")
    return best_params

def lgb_ranker(X_train, X_val, y_train, y_val, rank_feature_cols, hyperparameter_tuning=False):

    #y_train and y_val are 'next_points'
        
    X_train_grouped, y_train_rank, train_groups = prepare_season_groups(X_train, y_train)
    X_val_grouped, y_val_rank, val_groups = prepare_season_groups(X_val, y_val)
    X_train_rank = X_train_grouped[rank_feature_cols]
    X_val_rank = X_val_grouped[rank_feature_cols]

    if hyperparameter_tuning:
        best_params = _tune_ranker_params(
                X_train_grouped, y_train_rank, rank_feature_cols
            )
        ranker = _make_ranker(
            best_params,
            list(range(max(y_train_rank.max(), y_val_rank.max()) + 1))
        )
    else:
        ranker = lgb.LGBMRanker(
            objective='lambdarank',
            metric='ndcg',
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            random_state=42,
            verbosity=-1,
            label_gain=list(range(max(y_train_rank.max() + 1, y_val_rank.max() + 1)))
        )

    ranker.fit(
        X_train_rank,
        y_train_rank,
        group=train_groups,
        eval_set=[(X_val_rank, y_val_rank)],
        eval_group=[val_groups],
        eval_at=[10],
        callbacks=[
            lgb.early_stopping(20, verbose=False),
            lgb.log_evaluation(0)
        ]
    )

    val_predictions = ranker.predict(X_val_rank)
    val_ndcg_at_10 = _mean_ndcg_at_10(
        y_val_rank, val_predictions, val_groups
    )

    best_iteration = ranker.best_iteration_ or ranker.n_estimators
    X_full = pd.concat([X_train, X_val], ignore_index=True)
    y_full = np.concatenate([np.asarray(y_train).reshape(-1), np.asarray(y_val).reshape(-1)])
    X_full_grouped, y_full_rank, full_groups = prepare_season_groups(X_full, y_full)
    X_full_rank = X_full_grouped[rank_feature_cols]
    ranker.set_params(
        n_estimators=best_iteration,
        label_gain=list(range(y_full_rank.max() + 1))
    )
    ranker.fit(
        X_full_rank,
        y_full_rank,
        group=full_groups
    )

    #print(f'Validation NDCG@10: {val_ndcg_at_10:.4f}')
    return val_ndcg_at_10, ranker

def preprocess_players_gw_data(rank_players, feature_cols):
    
    rank_features = rank_players[feature_cols].copy()
    numeric_feature_cols = [col for col in feature_cols if col not in ['position', 'team']]
    rank_features[numeric_feature_cols] = rank_features[numeric_feature_cols].apply(pd.to_numeric, errors='coerce')
    rank_features[numeric_feature_cols] = rank_features[numeric_feature_cols].fillna(rank_features[numeric_feature_cols].median())
    
    return rank_features

def preprocessing_old(X_train, X_val, features):
    means = {}
    stds = {}
    for col in features:
        means[col] = X_train[col].mean()
        stds[col] = X_train[col].std()
        X_train[col + '_norm'] = (X_train[col] - means[col])/stds[col]
        X_val[col + '_norm'] = (X_val[col] - means[col])/stds[col]
    
    # X_train['metric'] = X_train['total_points_so_far_norm'] * X_train['form_norm'].max() + X_train['form_norm'] * X_train['total_points_so_far_norm'].max()
    # X_val['metric'] = X_val['total_points_so_far_norm'] * X_train['form_norm'].max() + X_val['form_norm'] * X_train['total_points_so_far_norm'].max()
    
    # for df_foo in [X_train, X_val]:
    #     df_foo['rank_metric_base'] = df_foo['metric'].rank(ascending=False).astype(int)

    return X_train, X_val
    
def interpretability(ranker, feature_cols, X, y, draw_trees=False):

    import pandas as pd
    import numpy as np
    from sklearn.feature_selection import mutual_info_regression
    import lightgbm
    import matplotlib.pyplot as plt

    mi_X = X[feature_cols].copy()
    categorical_features = [
        col for col in feature_cols
        if col == 'position'
        or isinstance(mi_X[col].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(mi_X[col])
    ]
    for col in categorical_features:
        mi_X[col] = pd.Categorical(mi_X[col]).codes

    discrete_features = np.asarray([
        col in categorical_features for col in feature_cols
    ])

    # Mutual information
    mi = mutual_info_regression(
        mi_X,
        np.asarray(y).reshape(-1),
        discrete_features=discrete_features,
        random_state=42
    )
    mi_scores = pd.Series(mi, index=feature_cols).sort_values(ascending=False)

    print("\nMutual information:")
    print(mi_scores.head(15) / mi_scores.sum())

    # Permutation importance
    ranker_feature_names = ranker.feature_name_
    importance = pd.Series(
        ranker.feature_importances_,
        index=ranker_feature_names
    ).sort_values(ascending=False)

    print("\nPermutation importance:")
    print(importance.head(15))

    # if 'next_fixture_difficulty' in X.columns:
    #     plot_df = pd.DataFrame({
    #         'next_fixture_difficulty': pd.to_numeric(
    #             X['next_fixture_difficulty'], errors='coerce'
    #         ),
    #         'y': np.asarray(y).reshape(-1)
    #     }).dropna()

    #     plt.figure(figsize=(8, 5))
    #     plt.scatter(
    #         plot_df['next_fixture_difficulty'],
    #         plot_df['y'],
    #         alpha=0.25,
    #         s=12,
    #         label='Players'
    #     )

    #     mean_points = plot_df.groupby(
    #         'next_fixture_difficulty', sort=True
    #     )['y'].mean()
    #     plt.plot(
    #         mean_points.index,
    #         mean_points.values,
    #         color='red',
    #         marker='o',
    #         linewidth=2,
    #         label='Mean next points'
    #     )
    #     plt.xlabel('next_fixture_difficulty')
    #     plt.ylabel('y (next_points)')
    #     plt.title('Next fixture difficulty vs target')
    #     plt.legend()
    #     plt.grid(True, alpha=0.3)
    #     plt.tight_layout()
    #     plt.show()

    if draw_trees:
        # Tree visualization
        booster = ranker.booster_

        for i in range(booster.num_trees()):
            ax = lightgbm.plot_tree(ranker, tree_index=i, figsize=(24, 16), dpi=200)
            ax.set_title(f"Tree {i}")
            plt.show()