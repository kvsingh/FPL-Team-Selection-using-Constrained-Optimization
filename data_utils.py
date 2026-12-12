import pandas as pd
import numpy as np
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

    gw_level_points = pd.concat(season_data, ignore_index=True)

    # print (gw_level_points.columns)
    
    cols_to_keep = ['season', 'name', 'team', 'position', 'defensive_contribution', 'total_points', 'GW', 'fixture_difficulty', 'xP', 'was_home', 'value', 'expected_goal_involvements']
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
    df_gw["log_total_points_so_far"] = np.log(df_gw["total_points_so_far"])
    
    for col in ['total_points', 'xP', 'expected_goal_involvements']:
        min_periods = form_min_periods if col == 'total_points' else 6
        #min_periods = 1
        df_gw[col + '_last6'] = (df_gw.groupby(player_season)[col]
        .transform(lambda x: x.rolling(6, min_periods=min_periods).mean())
        )

    df_gw.drop(columns=['xP'], inplace=True)
    #df_gw.rename(columns={'total_points_last6': 'form', 'xP_last6': 'xP', 'expected_goal_involvements_last6': 'xGI'}, inplace=True)
    df_gw.rename(columns={'total_points_last6': 'form', 'xP_last6': 'xP', 'expected_goal_involvements': 'xGI'}, inplace=True)
    df_gw['log_form'] = np.log(df_gw["form"])
        
    #Get a single dataframe containing form, total_points for each player and average points in remaining games
    future = df_gw[(df_gw["GW"] >= num_gws_before_wildcard+1) & (df_gw["GW"] <= num_gws_before_wildcard+num_future_gws)]
    prev = df_gw[df_gw["GW"] <= num_gws_before_wildcard]

    df_players = df_gw[df_gw["GW"] == num_gws_before_wildcard].copy()

    #print (df_players.columns)
    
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

    def_by_gameweek = (
        prev.groupby(player_season + ['GW'])['defensive_contribution'] 
        .sum(min_count=1)
        .unstack('GW')
    ) 
    def_exp = exp_decay_points(
        def_by_gameweek, halflife=4.0
    ).rename('defensive_contribution_exp').reset_index()
    df_players = df_players.merge(
        def_exp, on=player_season, how='left', validate='many_to_one'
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

    df_players = df_players[~df_players['form'].isna()]
    df_players.index = range(df_players.shape[0])

    position_categories = ['GKP', 'DEF', 'MID', 'FWD']
    df_players['position'] = df_players['position'].replace({'GK': 'GKP'})
    df_players['position'] = pd.Categorical(df_players['position'], categories=position_categories)

    return df_players

def get_inference_features(rank_players, player_xgi_records, num_gws_before_wildcard, team_categories, 
                           position_categories, fixtures, current_fixture_teams, last_season):
    
    player_xgi_history = pd.DataFrame(player_xgi_records)
    player_xgi_history['expected_goal_involvements'] = pd.to_numeric(
        player_xgi_history['expected_goal_involvements'], errors='coerce'
    )
    xgi_by_gameweek = (
        player_xgi_history.groupby(['player_id', 'round'])['expected_goal_involvements']
        .sum(min_count=1)
        .unstack('round')
    )
    xgi_current = xgi_by_gameweek.reindex(columns=[num_gws_before_wildcard])[num_gws_before_wildcard]
    rank_players['xGI'] = rank_players['player_id'].map(xgi_current)
    xgi_exp = exp_decay_points(xgi_by_gameweek, halflife=4.0)
    rank_players['xGI_exp'] = rank_players['player_id'].map(xgi_exp).fillna(0)

    rank_players['total_points_so_far'] = rank_players['total_points']
    rank_players['form'] = rank_players['form'].replace(np.nan, 0)
    rank_players['value'] = rank_players['now_cost'] * 10
    rank_players['position'] = pd.Categorical(rank_players['position_name'], categories=position_categories)
    rank_players['team'] = pd.Categorical(
        rank_players['club_name'], categories=team_categories
    )

    # current_team_positions = get_team_positions(
    # fixtures, current_fixture_teams, num_gws_before_wildcard
    # ).set_index('team')['position']

    # last_season_positions = get_team_positions(
    #     pd.read_csv(f'data/fixtures/fixtures_{last_season}.csv'),
    #     pd.read_csv(f'data/gw_level/merged_gw_{last_season}.csv')
    # ).set_index('team')['position']

    # rank_players['team_position_after_gw'] = rank_players['club_name'].map(
    #     current_team_positions
    # )
    # rank_players['last_season_position'] = rank_players['club_name'].map(
    #     last_season_positions
    # )

    return rank_players

def map_and_merge_picks(picks):

    player_idlist = pd.read_csv("data/player_idlist.csv")
    player_idlist['player_name_from_id_list'] = (
        player_idlist['first_name'].fillna('') + ' ' + player_idlist['second_name'].fillna('')
    ).str.strip()
    picks = picks.merge(
        player_idlist[['id', 'player_name_from_id_list']],
        left_on='player_id',
        right_on='id',
        how='left',
        validate='many_to_one',
    ).drop(columns='id')

    ranked = pd.read_csv('ranked_players.csv')
    ranked.insert(0, 'ranked_players_rank', np.arange(1, len(ranked) + 1))

    # These IDs have display names in the ranking CSV that differ from player_idlist.csv.
    rank_name_overrides = {
        1: 'David Raya',
        4: 'Gabriel Gabriel',
        356: 'Virgil Virgil',
        156: 'Pedro Neto',
        166: 'Nicolas N.Jackson',
        79: 'Francisco Evanilson Evanilson',
        496: 'Antonín Kinsky'
    }

    picks['ranked_player_name'] = picks['player_id'].map(rank_name_overrides).fillna(
        picks['player_name_from_id_list']
    )

    gw_ranked_picks = picks.merge(
    ranked,
    left_on='ranked_player_name',
    right_on='player_name',
    how='left',
    validate='many_to_one',
    ).drop(columns='player_name')

    return gw_ranked_picks