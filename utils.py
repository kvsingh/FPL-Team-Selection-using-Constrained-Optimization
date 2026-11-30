import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import ndcg_score, precision_score
from sklearn.model_selection import ParameterSampler

from decay import exp_decay_points

def get_team_positions(fixtures, season_points, through_gameweek=None):
    fixture_teams = season_points[['fixture', 'team', 'was_home']].drop_duplicates()
    fixture_teams = fixture_teams.pivot(
        index='fixture', columns='was_home', values='team'
    ).rename(columns={False: 'team_a_name', True: 'team_h_name'})
    matches = fixtures.merge(
        fixture_teams,
        left_on='id',
        right_index=True,
        how='left',
        validate='one_to_one'
    )
    if through_gameweek is not None:
        matches = matches[matches['event'] <= through_gameweek]

    matches = matches[
        matches['finished']
        & matches['team_h_score'].notna()
        & matches['team_a_score'].notna()
    ]
    home_score = matches['team_h_score']
    away_score = matches['team_a_score']
    home_results = pd.DataFrame({
        'team': matches['team_h_name'],
        'points': np.where(home_score > away_score, 3, np.where(home_score == away_score, 1, 0)),
        'goals_for': home_score,
        'goal_difference': home_score - away_score
    })
    away_results = pd.DataFrame({
        'team': matches['team_a_name'],
        'points': np.where(away_score > home_score, 3, np.where(away_score == home_score, 1, 0)),
        'goals_for': away_score,
        'goal_difference': away_score - home_score
    })
    table = pd.concat([home_results, away_results], ignore_index=True).groupby(
        'team', as_index=False
    ).sum()
    table = pd.DataFrame({'team': season_points['team'].dropna().unique()}).merge(
        table, on='team', how='left'
    ).fillna(0)
    table = table.sort_values(
        ['points', 'goal_difference', 'goals_for', 'team'],
        ascending=[False, False, False, True],
        kind='stable'
    ).reset_index(drop=True)
    table['position'] = np.arange(1, len(table) + 1)
    return table[['team', 'position']]

def get_historical_data(num_gws_before_wildcard, num_future_gws, form_min_periods=6):

    if not 1 <= form_min_periods <= 6:
        raise ValueError("form_min_periods must be between 1 and 6")

    seasons = ['21_22', '22_23', '23_24', '24_25', '25_26']
    season_data = []
    team_feature_data = []
    final_positions = {}
    for season_index, season in enumerate(seasons):
        season_points = pd.read_csv(f'data/gw_level/merged_gw_{season}.csv')
        fixtures = pd.read_csv(f'data/fixtures/fixtures_{season}.csv')
        team_positions = get_team_positions(
            fixtures, season_points, num_gws_before_wildcard
        ).rename(columns={'position': 'team_position_after_gw'})
        if season_index:
            previous_season_positions = final_positions[seasons[season_index - 1]]
            team_positions = team_positions.merge(
                previous_season_positions.rename(
                    columns={'position': 'last_season_position'}
                ),
                on='team',
                how='left',
                validate='one_to_one'
            )
        else:
            team_positions['last_season_position'] = np.nan
        team_positions['season'] = season
        team_feature_data.append(team_positions)
        final_positions[season] = get_team_positions(fixtures, season_points)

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

    print (final_positions)

    gw_level_points = pd.concat(season_data, ignore_index=True)

    # import pdb
    # pdb.set_trace()
    #print (gw_level_points.columns)
    
    cols_to_keep = ['season', 'name', 'team', 'position', 'total_points', 'GW', 'fixture_difficulty', 'xP', 'was_home', 'value', 'expected_goal_involvements']
    df_gw = gw_level_points[cols_to_keep]
    df_gw = df_gw.merge(
        pd.concat(team_feature_data, ignore_index=True),
        on=['season', 'team'],
        how='left',
        validate='many_to_one'
    )

    # num_gws_before_wildcard = 12
    # num_future_gws = 12

    df_gw = df_gw[df_gw['GW'] <= (num_gws_before_wildcard + num_future_gws)]

    player_season = ['season', 'name']
    df_gw['total_points_so_far'] = df_gw.groupby(player_season)['total_points'].cumsum()

    for col in ['total_points', 'xP', 'expected_goal_involvements']:
        min_periods = form_min_periods if col == 'total_points' else 6
        #min_periods = 1
        df_gw[col + '_last6'] = (df_gw.groupby(player_season)[col]
        .transform(lambda x: x.rolling(6, min_periods=min_periods).mean())
        )

    df_gw.drop(columns=['xP'], inplace=True)
    #df_gw.rename(columns={'total_points_last6': 'form', 'xP_last6': 'xP', 'expected_goal_involvements_last6': 'xGI'}, inplace=True)
    df_gw.rename(columns={'total_points_last6': 'form', 'xP_last6': 'xP', 'expected_goal_involvements': 'xGI'}, inplace=True)
    
    #Get a single dataframe containing form, total_points for each player and average points in remaining games
    future = df_gw[(df_gw["GW"] >= num_gws_before_wildcard+1) & (df_gw["GW"] <= num_gws_before_wildcard+num_future_gws)]
    prev = df_gw[df_gw["GW"] <= num_gws_before_wildcard]

    df_players = df_gw[df_gw["GW"] == num_gws_before_wildcard].copy()

    #prev[prev['season']=="25_26"].to_csv(f'data/processed/prev_{num_gws_before_wildcard}.csv', index=False)
    df_foo = prev[prev['season']=="25_26"]
    #print (len(df_foo[['name', 'GW']].drop_duplicates()))
    #print (df_foo[df_foo.duplicated(subset=['name', 'GW'], keep=False)])

    xgi_by_gameweek = (
        prev.groupby(player_season + ['GW'])['xGI']
        .sum(min_count=1)
        .unstack('GW')
    )
    xgi_exp = exp_decay_points(
        xgi_by_gameweek, halflife=4.0
    ).rename('xGI_exp').reset_index()
    df_players = df_players.merge(
        xgi_exp, on=player_season, how='left', validate='many_to_one'
    )
    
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

    team_categories = sorted(gw_level_points['team'].dropna().unique())
    df_players['team'] = pd.Categorical(
        df_players['team'], categories=team_categories
    )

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