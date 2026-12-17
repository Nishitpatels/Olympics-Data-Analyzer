import pandas as pd


def preprocess(df: pd.DataFrame, region_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare Olympic athlete data and attach country/region names."""
    required_df = {"Season", "NOC", "Medal"}
    required_regions = {"NOC", "region"}

    missing_df = required_df - set(df.columns)
    missing_regions = required_regions - set(region_df.columns)

    if missing_df:
        raise ValueError(f"athlete_events data is missing columns: {sorted(missing_df)}")
    if missing_regions:
        raise ValueError(f"noc_regions data is missing columns: {sorted(missing_regions)}")

    # Work on copies so the original input DataFrames are not modified.
    df = df.copy()
    region_df = region_df[["NOC", "region"]].drop_duplicates(subset="NOC")

    # Keep Summer Olympic records only.
    df = df.loc[df["Season"].eq("Summer")].copy()

    # Attach the country/region name for each NOC.
    df = df.merge(region_df, on="NOC", how="left", validate="many_to_one")

    # Remove duplicate athlete-event records.
    df = df.drop_duplicates().copy()

    # Create consistent medal indicator columns, including when a medal type
    # is absent from the selected data.
    medal_dummies = pd.get_dummies(df["Medal"])
    for medal in ("Gold", "Silver", "Bronze"):
        if medal not in medal_dummies.columns:
            medal_dummies[medal] = 0

    medal_dummies = medal_dummies[["Gold", "Silver", "Bronze"]].astype("int64")
    df = pd.concat([df, medal_dummies], axis=1)

    return df
