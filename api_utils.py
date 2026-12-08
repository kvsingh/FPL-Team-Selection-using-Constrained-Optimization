from itertools import repeat
import pandas as pd
import kagglehub
import os
import shutil
import json
from urllib.request import urlopen
from urllib.request import Request
from concurrent.futures import ThreadPoolExecutor

def fetch_player_xgi_history(player_id, num_gws_before_wildcard):
    
    history_url = f'https://fantasy.premierleague.com/api/element-summary/{player_id}/'
    request = Request(history_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urlopen(request, timeout=30) as response:
        player_history = json.loads(response.read().decode('utf-8'))['history']
    return [
        {
            'player_id': int(player_id),
            'round': int(event['round']),
            'expected_goal_involvements': event['expected_goal_involvements'],
        }
        for event in player_history
        if int(event['round']) <= num_gws_before_wildcard
    ]

def fetch_players_xgi_history(rank_players, num_gws_before_wildcard):
    
    player_ids = rank_players['player_id'].dropna().astype(int).unique().tolist()
    with ThreadPoolExecutor(max_workers=8) as executor:
        player_xgi_records = [
            record
            for player_records in executor.map(fetch_player_xgi_history, player_ids, repeat(num_gws_before_wildcard, len(player_ids)))
            for record in player_records
        ]
    if not player_xgi_records:
        raise ValueError('FPL player history returned no xGI records')

    return player_xgi_records

def get_current_gw_stats(num_gws_before_wildcard, data_dir):

    cache_path = kagglehub.dataset_download("calvinrostanto/fantasy-premier-league-2025-2026")

    old_file = os.path.join(cache_path, "fpl_player_statistics.csv")
    new_filename = "fpl_player_statistics_" + str(num_gws_before_wildcard) + ".csv"
    new_file = os.path.join(data_dir, new_filename)

    shutil.copy2(old_file, new_file)

    return new_file

def update_fixture_difficulty(rank_players, num_gws_before_wildcard, num_future_gws):

    team_mapping = pd.read_csv('data/fpl_team_mapping.csv')
    team_id_to_club = team_mapping.set_index('team_id')['club_name']
    fixtures = pd.read_csv('data/fixtures/fixtures_26_27.csv')

    fixtures_url = 'https://fantasy.premierleague.com/api/fixtures/'
    request = Request(fixtures_url, headers={'User-Agent': 'Mozilla/5.0'})
        
    with urlopen(request, timeout=30) as response:
        api_fixtures = pd.DataFrame(json.loads(response.read().decode('utf-8')))

    difficulty_cols = ['team_h_difficulty', 'team_a_difficulty']
    api_difficulties = api_fixtures.set_index('id')[difficulty_cols]

    # Update matching fixtures; keep all other CSV columns unchanged.
    for col in difficulty_cols:
        fixtures[col] = fixtures['id'].map(api_difficulties[col])

    fixtures.to_csv('data/fixtures/fixtures_26_27_GW_.csv', index=False)
    
    fixtures['kickoff_time'] = pd.to_datetime(fixtures['kickoff_time'], utc=True)
    fixtures['home_club'] = fixtures['team_h'].map(team_id_to_club)
    fixtures['away_club'] = fixtures['team_a'].map(team_id_to_club)

    home_fixtures = fixtures[
        ['id', 'kickoff_time', 'home_club', 'team_h_difficulty']
    ].rename(columns={'home_club': 'club_name', 'team_h_difficulty': 'difficulty'})
    away_fixtures = fixtures[
        ['id', 'kickoff_time', 'away_club', 'team_a_difficulty']
    ].rename(columns={'away_club': 'club_name', 'team_a_difficulty': 'difficulty'})

    team_fixtures = pd.concat([home_fixtures, away_fixtures], ignore_index=True)
    team_fixtures = team_fixtures.sort_values(
        ['club_name', 'kickoff_time', 'id'], kind='stable'
    )
    team_fixtures['fixture_number'] = team_fixtures.groupby('club_name').cumcount() + 1

    next_fixtures = team_fixtures[
        (team_fixtures['fixture_number'] > num_gws_before_wildcard) &
        (team_fixtures['fixture_number'] <= num_gws_before_wildcard + num_future_gws)
    ]
    next_difficulty = next_fixtures.groupby('club_name')['difficulty'].mean()

    prev_fixtures = team_fixtures[team_fixtures['fixture_number'] < num_gws_before_wildcard]
    prev_difficulty = prev_fixtures.groupby('club_name')['difficulty'].mean()

    rank_players['next_fixture_difficulty'] = rank_players['club_name'].map(
        next_difficulty
    )
    rank_players['previous_fixture_difficulty'] = rank_players['club_name'].map(
        prev_difficulty
    )

    current_fixture_teams = pd.concat([
    fixtures[['id', 'team_h']].rename(
        columns={'id': 'fixture', 'team_h': 'team_id'}
    ).assign(was_home=True),
    fixtures[['id', 'team_a']].rename(
        columns={'id': 'fixture', 'team_a': 'team_id'}
    ).assign(was_home=False)
    ], ignore_index=True)
    current_fixture_teams['team'] = current_fixture_teams['team_id'].map(
        team_id_to_club
    )

    return current_fixture_teams, fixtures, rank_players

def get_current_picks(manager_id, gameweek):

    picks_url = f'https://fantasy.premierleague.com/api/entry/{manager_id}/event/{gameweek}/picks/'
    request = Request(picks_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urlopen(request, timeout=30) as response:
        gw_picks = json.loads(response.read().decode('utf-8'))['picks']

    picks = pd.DataFrame(gw_picks).rename(columns={
        'element': 'player_id',
        'position': 'pick_slot',
    })

    return picks

