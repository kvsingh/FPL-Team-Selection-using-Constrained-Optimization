ndcg_results = []
cols_x = ['xP', 'total_points_so_far', 'form', 'name', 'season', 'team', 'team_position_after_gw', 'last_season_position', 'next_fixture_difficulty', 'value', 'previous_fixture_difficulty']
feature_cols = [col for col in cols_x if col not in ['name', 'season']]
numeric_feature_cols = [col for col in feature_cols if col != 'team']

for gw_before_wildcard in range(3, 16):
    players = get_historical_data(gw_before_wildcard, num_future_gws, form_min_periods=min(gw_before_wildcard, 6))
    players = players.dropna(subset=['form']).reset_index(drop=True)
    X_gw = players[cols_x]
    y_gw = players[['next_points']]
    fold_scores = []

    for train_index, val_index in KFold(n_splits=2, shuffle=True, random_state=42).split(X_gw):
        X_train, X_val = X_gw.iloc[train_index].copy(), X_gw.iloc[val_index].copy()
        y_train, y_val = y_gw.iloc[train_index], y_gw.iloc[val_index]
        X_train, X_val = preprocessing(X_train, X_val, numeric_feature_cols)
        fold_ndcg, _ = lgb_ranker(X_train, X_val, y_train, y_val, feature_cols)
        fold_scores.append(fold_ndcg)

    ndcg_results.append({'num_gws_before_wildcard': gw_before_wildcard, 'avg_val_ndcg_lgb': np.mean(fold_scores)})

ndcg_results = pd.DataFrame(ndcg_results)
display(ndcg_results)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(ndcg_results['num_gws_before_wildcard'], ndcg_results['avg_val_ndcg_lgb'], marker='o')
plt.xticks(range(3, 16))
plt.xlabel('num_gws_before_wildcard')
plt.ylabel('avg_val_ndcg_lgb')
plt.title('LightGBM validation NDCG by gameweeks before wildcard')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('avg_val_ndcg_lgb_by_wildcard.png', dpi=150, bbox_inches='tight')
plt.show()













ndcg_results = []
cols_x = ['total_points_so_far', 'form', 'name', 'season', 'team', 'team_position_after_gw', 'last_season_position', 'next_fixture_difficulty', 'value', 'previous_fixture_difficulty']
feature_cols = [col for col in cols_x if col not in ['name', 'season']]
numeric_feature_cols = [col for col in feature_cols if col != 'team']

for gw_before_wildcard in range(3, 16):
    players = get_historical_data(gw_before_wildcard, num_future_gws, form_min_periods=min(gw_before_wildcard, 6))
    players = players.dropna(subset=['form']).reset_index(drop=True)
    X_gw = players[cols_x]
    y_gw = players[['next_points']]
    fold_scores = []

    for train_index, val_index in KFold(n_splits=2, shuffle=True, random_state=42).split(X_gw):
        X_train, X_val = X_gw.iloc[train_index].copy(), X_gw.iloc[val_index].copy()
        y_train, y_val = y_gw.iloc[train_index], y_gw.iloc[val_index]
        X_train, X_val = preprocessing(X_train, X_val, numeric_feature_cols)
        fold_ndcg, _ = lgb_ranker(X_train, X_val, y_train, y_val, feature_cols)
        fold_scores.append(fold_ndcg)

    ndcg_results.append({'num_gws_before_wildcard': gw_before_wildcard, 'avg_val_ndcg_lgb': np.mean(fold_scores)})

ndcg_results = pd.DataFrame(ndcg_results)
display(ndcg_results)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(ndcg_results['num_gws_before_wildcard'], ndcg_results['avg_val_ndcg_lgb'], marker='o')
plt.xticks(range(3, 16))
plt.xlabel('num_gws_before_wildcard')
plt.ylabel('avg_val_ndcg_lgb')
plt.title('LightGBM validation NDCG by gameweeks before wildcard')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('avg_val_ndcg_lgb_by_wildcard.png', dpi=150, bbox_inches='tight')
plt.show()


















import matplotlib.pyplot as plt

xgi_25_26 = pd.read_csv("data/gw_level/merged_gw_25_26.csv")
player_gw_xgi = (
    xgi_25_26.drop_duplicates(subset=["element", "fixture"])
    .groupby(["GW", "element"])["expected_goal_involvements"]
    .sum(min_count=1)
    .rename("xGI")
    .reset_index()
)
median_xgi_by_gw = player_gw_xgi.groupby("GW")["xGI"].median().sort_index()

plt.figure(figsize=(12, 6))
plt.plot(median_xgi_by_gw.index, median_xgi_by_gw.values, marker="o", linewidth=2)
plt.xticks(median_xgi_by_gw.index)
plt.xlabel("Gameweek")
plt.ylabel("Median xGI per player")
plt.title("Median Player xGI by Gameweek - 2025-26")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()