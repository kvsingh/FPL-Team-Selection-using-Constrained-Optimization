import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import ndcg_score, precision_score

from decay import exp_decay_points

def get_historical_data(num_gws_before_wildcard, num_future_gws, form_min_periods=6):

    if not 1 <= form_min_periods <= 6:
        raise ValueError("form_min_periods must be between 1 and 6")

    seasons = ['21_22', '22_23', '23_24', '24_25', '25_26']
    season_data = []
    for season in seasons:
        season_points = pd.read_csv(f'data/gw_level/merged_gw_{season}.csv')
        fixtures = pd.read_csv(f'data/fixtures/fixtures_{season}.csv')
        fixture_difficulties = fixtures[
            ['id', 'team_h_difficulty', 'team_a_difficulty']
        ].rename(columns={'id': 'fixture'})
        season_points = season_points.merge(
            fixture_difficulties,
            on='fixture',
            how='left'
        )
        season_points['fixture_difficulty'] = np.where(
            season_points['was_home'],
            season_points['team_h_difficulty'],
            season_points['team_a_difficulty']
        )
        season_data.append(season_points.assign(season=season))

    # import pdb
    # pdb.set_trace()

    gw_level_points = pd.concat(season_data, ignore_index=True)

    # import pdb
    # pdb.set_trace()
    #print (gw_level_points.columns)
    
    cols_to_keep = ['season', 'name', 'total_points', 'GW', 'fixture_difficulty', 'xP', 'was_home', 'value', 'expected_goal_involvements']
    df_gw = gw_level_points[cols_to_keep]

    # num_gws_before_wildcard = 12
    # num_future_gws = 12

    df_gw = df_gw[df_gw['GW'] <= (num_gws_before_wildcard + num_future_gws)]

    player_season = ['season', 'name']
    df_gw['total_points_so_far'] = df_gw.groupby(player_season)['total_points'].cumsum()

    for col in ['total_points', 'xP', 'expected_goal_involvements']:
        min_periods = form_min_periods if col == 'total_points' else 6
        df_gw[col + '_last6'] = (df_gw.groupby(player_season)[col]
        .transform(lambda x: x.rolling(6, min_periods=min_periods).mean())
        )

    df_gw.drop(columns=['xP', 'expected_goal_involvements'], inplace=True)
    df_gw.rename(columns={'total_points_last6': 'form', 'xP_last6': 'xP', 'expected_goal_involvements_last6': 'xGI'}, inplace=True)

    #Get a single dataframe containing form, total_points for each player and average points in remaining games
    future = df_gw[(df_gw["GW"] >= num_gws_before_wildcard+1) & (df_gw["GW"] <= num_gws_before_wildcard+num_future_gws)]
    prev = df_gw[df_gw["GW"] <= num_gws_before_wildcard]

    df_players = df_gw[df_gw["GW"] == num_gws_before_wildcard].copy()
    #df_players['form_exp'] = exp_decay_points(prev.pivot(index='name', columns='GW', values='total_points'), halflife=4.0)
    
    future = future.sort_values(['name', 'GW'], kind='stable')
    next_metrics = future.groupby(player_season).agg(
        next_points=('total_points', 'sum'),
        next_fixture_difficulty=('fixture_difficulty', 'mean'),
        next_home_ratio=('was_home', 'mean')
    ).reset_index()
    previous_metrics = prev.groupby(player_season).agg(
        previous_fixture_difficulty=('fixture_difficulty', 'mean')
    ).reset_index()
    df_players = df_players.merge(next_metrics, on=player_season, how='left')
    df_players = df_players.merge(previous_metrics, on=player_season, how='left')
    #df_players["value"] = np.log(df_players["value"])

    return df_players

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

def lgb_ranker(X_train, X_val, y_train, y_val, rank_feature_cols):

    #y_train and y_val are 'next_points'
        
    X_train_grouped, y_train_rank, train_groups = prepare_season_groups(X_train, y_train)
    X_val_grouped, y_val_rank, val_groups = prepare_season_groups(X_val, y_val)
    X_train_rank = X_train_grouped[rank_feature_cols]
    X_val_rank = X_val_grouped[rank_feature_cols]

    # print("raw train unique:", len(np.unique(y_train_values)))
    # print("raw val unique:", len(np.unique(y_val_values)))
    # print("train rank range:", y_train_rank.min(), y_train_rank.max())
    # print("val rank range:", y_val_rank.min(), y_val_rank.max())
    # print("train rank labels:", np.unique(y_train_rank))
    # print("val rank labels:", np.unique(y_val_rank))
    # import pdb
    # pdb.set_trace()
    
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
    season_ndcg_scores = []
    start = 0
    for group_size in val_groups:
        end = start + group_size
        season_ndcg_scores.append(ndcg_score(
            [y_val_rank[start:end]],
            [val_predictions[start:end]],
            k=10
        ))
        start = end
    val_ndcg_at_10 = np.mean(season_ndcg_scores)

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

def xp_baseline_ndcg_at_10(X_val, y_val):
    """Return mean per-season validation NDCG@10 when ranking by xP.
    """
    X_val_grouped, y_val_rank, val_groups = prepare_season_groups(X_val, y_val)
    xp_predictions = X_val_grouped['xP'].to_numpy()

    season_ndcg_scores = []
    start = 0
    for group_size in val_groups:
        end = start + group_size
        season_ndcg_scores.append(ndcg_score(
            [y_val_rank[start:end]],
            [xp_predictions[start:end]],
            k=10
        ))
        start = end

    return np.mean(season_ndcg_scores)

def preprocessing(X_train, X_val, features):
    means = {}
    stds = {}
    for col in features:
        means[col] = X_train[col].mean()
        stds[col] = X_train[col].std()
        X_train[col + '_norm'] = (X_train[col] - means[col])/stds[col]
        X_val[col + '_norm'] = (X_val[col] - means[col])/stds[col]
    
    X_train['metric'] = X_train['total_points_so_far_norm'] * X_train['form_norm'].max() + X_train['form_norm'] * X_train['total_points_so_far_norm'].max()
    X_val['metric'] = X_val['total_points_so_far_norm'] * X_train['form_norm'].max() + X_val['form_norm'] * X_train['total_points_so_far_norm'].max()
    
    for df_foo in [X_train, X_val]:
        df_foo['rank_metric_base'] = df_foo['metric'].rank(ascending=False).astype(int)

    return X_train, X_val

#w1 and w2 : between 0 and 1
def optimal_weights(X_train, X_val, y_train, y_val):

    best = (-1, None)
    K = 20
    
    X_train['actual_rank'] = y_train['next_points'].rank(ascending=False).astype(int)
    true_topK = set(X_train.nsmallest(K, "actual_rank").index)
        
    for w1 in np.linspace(0, 1, 40):
        if w1 < 0.1:
            continue
        w2 = 1 - w1
        score = w1 * X_train['form_norm'] + w2 * X_train['total_points_so_far_norm']
        X_train["score"] = score
        X_train['rank_metric'] = X_train['score'].rank(ascending=False).astype(int)
        pred_topK = set(X_train.nsmallest(K, "rank_metric").index)
        
        acc = len(true_topK & pred_topK) / K
        
        if acc > best[0]:
            best = (acc, (w1, w2))
        
    print (f"Best w1 : {best[1][0]:.2f} and w2 : {best[1][1]:.2f}")
    
    pred_topK_base = set(X_train.nsmallest(K, "rank_metric_base").index)
    train_acc_base = len(true_topK & pred_topK_base) / K        
    
    X_val['actual_rank'] = y_val['next_points'].rank(ascending=False).astype(int)
    true_topK = set(X_val.nsmallest(K, "actual_rank").index)
        
    w1 = best[1][0]
    w2 = best[1][1]
    score = w1 * X_val['form_norm'] + w2 * X_val['total_points_so_far_norm']
    
    X_val["score"] = score
    X_val['rank_metric'] = X_val['score'].rank(ascending=False).astype(int)
    pred_topK = set(X_val.nsmallest(K, "rank_metric").index)
    acc = len(true_topK & pred_topK) / K
    
    pred_topK_base = set(X_val.nsmallest(K, "rank_metric_base").index)
    acc_base = len(true_topK & pred_topK_base) / K  

    #return (acc, best[0])

    y_val_rank = convert_to_rank(y_val)
    val_predictions = X_val['rank_metric'].values

    return ndcg_score(
            [y_val_rank],
            [val_predictions],
            k=10
        )
    
def interpretability(ranker, feature_cols, X, y):

    import pandas as pd
    from sklearn.feature_selection import mutual_info_regression
    import lightgbm
    import matplotlib.pyplot as plt

    # Mutual information
    mi = mutual_info_regression(X[feature_cols], y, random_state=42)
    mi_scores = pd.Series(mi, index=feature_cols).sort_values(ascending=False)

    print("\nMutual information:")
    print(mi_scores.head(15)/mi_scores.sum())

    # Permutation importance
    importance = pd.Series(
    ranker.feature_importances_,
    index=feature_cols
    ).sort_values(ascending=False)

    print("\nPermutation importance:")
    print(importance.head(15))

    # Tree visualization
    booster = ranker.booster_

    for i in range(booster.num_trees()):
        ax = lightgbm.plot_tree(ranker, tree_index=i, figsize=(24, 16), dpi=200)
        ax.set_title(f"Tree {i}")
        plt.show()