import pandas as pd

# Gardé ici pour que `from src.data.dataset import load_and_clean` marche toujours
from .preprocessing import load_and_clean  # noqa: F401


def filter_and_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Crée la cible à t+30 min et la baseline de persistance, filtre les trous de collecte
    et retourne le découpage chronologique (train_df, val_df, test_df) avec embargo.
    """
    g = df.groupby('station_code')
    bikes_futur = g['bikes_available'].shift(-2)
    time_futur = g['collected_at_utc'].shift(-2)
    delta_futur = (time_futur - df['collected_at_utc']).dt.total_seconds() / 60

    df_clean = df[delta_futur.between(29, 31)].copy()
    df_clean['cible'] = (bikes_futur.loc[df_clean.index] < 2).astype(int)
    df_clean['pred_persistance'] = (df_clean['bikes_available'] < 2).astype(int)

    tz = df_clean['collected_at_paris'].dt.tz
    cutoff_val = pd.Timestamp('2026-09-26 00:00:00', tz=tz)
    cutoff_test = pd.Timestamp('2026-10-02 00:00:00', tz=tz)
    embargo = pd.Timedelta(minutes=30)

    train_df = df_clean[df_clean['collected_at_paris'] < (cutoff_val - embargo)].copy()
    val_df = df_clean[
        (df_clean['collected_at_paris'] >= cutoff_val) &
        (df_clean['collected_at_paris'] < (cutoff_test - embargo))
    ].copy()
    test_df = df_clean[df_clean['collected_at_paris'] >= cutoff_test].copy()

    return train_df, val_df, test_df
