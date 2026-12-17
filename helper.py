import numpy as np
import pandas as pd


MEDAL_COLUMNS = ["Gold", "Silver", "Bronze"]
MEDAL_RECORD_KEYS = [
    "Team", "NOC", "Games", "Year", "City", "Sport", "Event", "Medal"
]


def _medal_records(df: pd.DataFrame) -> pd.DataFrame:
    """Return one record per team/NOC/event/medal for medal counting."""
    available_keys = [col for col in MEDAL_RECORD_KEYS if col in df.columns]
    return df.dropna(subset=["Medal"]).drop_duplicates(subset=available_keys).copy()


def fetch_medal_tally(df: pd.DataFrame, year, country: str) -> pd.DataFrame:
    medal_df = _medal_records(df)

    if year != "Overall":
        medal_df = medal_df.loc[medal_df["Year"].eq(int(year))]
    if country != "Overall":
        medal_df = medal_df.loc[medal_df["region"].eq(country)]

    if year == "Overall" and country != "Overall":
        group_column = "Year"
        sort_columns = ["Year"]
        ascending = True
    else:
        group_column = "region"
        sort_columns = ["Gold", "Silver", "Bronze"]
        ascending = [False, False, False]

    if medal_df.empty:
        result_columns = [group_column] + MEDAL_COLUMNS + ["total"]
        return pd.DataFrame(columns=result_columns)

    tally = (
        medal_df.groupby(group_column)[MEDAL_COLUMNS]
        .sum()
        .reset_index()
    )
    tally["total"] = tally[MEDAL_COLUMNS].sum(axis=1)
    return tally.sort_values(sort_columns, ascending=ascending).reset_index(drop=True)


def medal_tally(df: pd.DataFrame) -> pd.DataFrame:
    return fetch_medal_tally(df, "Overall", "Overall")


def country_year_list(df: pd.DataFrame):
    years = sorted(df["Year"].dropna().unique().tolist())
    years.insert(0, "Overall")

    countries = sorted(df["region"].dropna().unique().tolist())
    countries.insert(0, "Overall")
    return years, countries


def _count_by_year(df: pd.DataFrame, column: str, output_name: str) -> pd.DataFrame:
    required = ["Year", column]
    if any(col not in df.columns for col in required):
        return pd.DataFrame(columns=["Edition", output_name])

    result = (
        df.dropna(subset=required)
        .drop_duplicates(subset=["Year", column])
        .groupby("Year")[column]
        .nunique()
        .rename(output_name)
        .reset_index()
        .rename(columns={"Year": "Edition"})
        .sort_values("Edition")
        .reset_index(drop=True)
    )
    return result


def participating_nations_over_time(df: pd.DataFrame, col: str = "region"):
    return _count_by_year(df, col, "No. of Countries")


def events_over_time(df: pd.DataFrame, col: str = "Event"):
    return _count_by_year(df, col, "No. of Events")


def athletes_over_time(df: pd.DataFrame, col: str = "Name"):
    return _count_by_year(df, col, "No. of Athletes")


def most_successful(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    temp_df = df.dropna(subset=["Medal"]).copy()
    if sport != "Overall":
        temp_df = temp_df.loc[temp_df["Sport"].eq(sport)]

    result = (
        temp_df.groupby("Name")
        .size()
        .nlargest(15)
        .rename("Medals")
        .reset_index()
    )
    athlete_info = df[["Name", "Sport", "region"]].drop_duplicates(subset="Name")
    return result.merge(athlete_info, on="Name", how="left")


def yearwise_medal_tally(df: pd.DataFrame, country: str) -> pd.DataFrame:
    temp_df = _medal_records(df)
    temp_df = temp_df.loc[temp_df["region"].eq(country)]
    if temp_df.empty:
        return pd.DataFrame(columns=["Year", "Medal"])

    return (
        temp_df.groupby("Year")["Medal"]
        .count()
        .rename("Medal")
        .reset_index()
        .sort_values("Year")
    )


def country_event_heatmap(df: pd.DataFrame, country: str) -> pd.DataFrame:
    temp_df = _medal_records(df)
    temp_df = temp_df.loc[temp_df["region"].eq(country)]
    if temp_df.empty:
        return pd.DataFrame()

    return temp_df.pivot_table(
        index="Sport",
        columns="Year",
        values="Medal",
        aggfunc="count",
        fill_value=0,
    )


def countrywise_most_successful(df: pd.DataFrame, country: str) -> pd.DataFrame:
    temp_df = df.dropna(subset=["Medal"]).copy()
    temp_df = temp_df.loc[temp_df["region"].eq(country)]

    result = (
        temp_df.groupby("Name")
        .size()
        .nlargest(10)
        .rename("Medals")
        .reset_index()
    )
    athlete_info = df[["Name", "Sport"]].drop_duplicates(subset="Name")
    return result.merge(athlete_info, on="Name", how="left")


def weight_v_height(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    athlete_df = df.drop_duplicates(subset=["Name", "Sport", "region"]).copy()
    athlete_df["Medal"] = athlete_df["Medal"].fillna("No Medal")

    if sport != "Overall":
        athlete_df = athlete_df.loc[athlete_df["Sport"].eq(sport)]
    return athlete_df.dropna(subset=["Height", "Weight"])


def men_vs_women(df: pd.DataFrame) -> pd.DataFrame:
    athlete_df = df.drop_duplicates(subset=["Name", "Sport", "region", "Year"]).copy()

    counts = (
        athlete_df.pivot_table(
            index="Year",
            columns="Sex",
            values="Name",
            aggfunc="nunique",
            fill_value=0,
        )
        .rename(columns={"M": "Male", "F": "Female"})
    )

    for column in ("Male", "Female"):
        if column not in counts.columns:
            counts[column] = 0

    return counts[["Male", "Female"]].reset_index().sort_values("Year")
