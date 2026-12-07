import cvxpy as cp

def create_team(df):

    values = df['metric']
    costs = df['now_cost'].tolist()
    positions = df['position_name'].tolist()
    budget = 84.1                   # Budget constraint - select only 11 players and select 
                                    # the 4 substitutes with minimum value players
                                    
    n = len(values)            
    max_items = 11

    # Decision variables
    x = cp.Variable(n, boolean=True)  # Binary variables: 1 if player is selected, 0 otherwise

    # Objective function
    objective = cp.Maximize(cp.sum(cp.multiply(values, x)))

    fwd_indices = df[df['position_name']=='FWD'].index.tolist()
    mid_indices = df[df['position_name']=='MID'].index.tolist()
    def_indices = df[df['position_name']=='DEF'].index.tolist()
    gkp_indices = df[df['position_name']=='GKP'].index.tolist()


    # Constraint: total cost ≤ budget, number of players in each position, and total number of players selected
    constraints = [
        cp.sum(cp.multiply(costs, x)) <= budget,
        cp.sum(x) <= max_items,
        cp.sum(x[fwd_indices]) <= 3,
        cp.sum(x[mid_indices]) <= 4,
        cp.sum(x[def_indices]) <= 4,
        cp.sum(x[gkp_indices]) == 1
        ]

    constraints.extend(
        cp.sum(x[club_indices]) <= 3
        for club_indices in df.groupby('club_name').indices.values()
    )

    problem = cp.Problem(objective, constraints)
    problem.solve()

    #print the selected players after GW 32 for 2025-26 season
    selected_players = df[['player_name', 'position_name', 'now_cost', 'form', 'total_points', 'metric', 'club_name']][x.value.astype(bool)].sort_values(by='position_name')
    print(selected_players)

    return selected_players