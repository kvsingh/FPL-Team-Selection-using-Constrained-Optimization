import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_utils import get_historical_data
import matplotlib.pyplot as plt

num_gws_before_wildcard = 14
num_future_gws = 6
df_players = get_historical_data(num_gws_before_wildcard, num_future_gws)

total_points_stats = (
    df_players.groupby("season")["total_points_so_far"]
    .agg(["mean", "std"])
)
print(total_points_stats)

plt.figure(figsize=(10, 6))
plt.hist(
    df_players["total_points_so_far"].dropna(),
    bins=30,
    edgecolor="black",
)
plt.xlabel("Total points so far")
plt.ylabel("Number of player-seasons")
plt.title("Distribution of total_points_so_far")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()