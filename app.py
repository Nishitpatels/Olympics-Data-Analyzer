from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

import helper
import preprocessor


# Resolve data files relative to this script, so the app works regardless
# of the directory from which Streamlit is launched.
BASE_DIR = Path(__file__).resolve().parent
ATHLETE_FILE = BASE_DIR / "athlete_events.csv.zip"
REGION_FILE = BASE_DIR / "noc_regions.csv"
SIDEBAR_IMAGE = BASE_DIR / "Olympics2.png"


st.set_page_config(
    page_title="Olympics Data Analyzer",
    page_icon="🏅",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data():
    if not ATHLETE_FILE.exists():
        raise FileNotFoundError(f"Could not find data file: {ATHLETE_FILE}")
    if not REGION_FILE.exists():
        raise FileNotFoundError(f"Could not find data file: {REGION_FILE}")

    athlete_data = pd.read_csv(ATHLETE_FILE)
    region_data = pd.read_csv(REGION_FILE)
    return preprocessor.preprocess(athlete_data, region_data)


try:
    df = load_data()
except Exception as exc:
    st.error(f"Unable to load or preprocess the Olympic data: {exc}")
    st.stop()


st.sidebar.title("Olympics Analysis")
if SIDEBAR_IMAGE.exists():
    st.sidebar.image(str(SIDEBAR_IMAGE))
else:
    st.sidebar.info("Optional sidebar image 'Olympics2.png' was not found.")

user_menu = st.sidebar.radio(
    "Select an Option",
    (
        "Medal Tally",
        "Overall Analysis",
        "Country-wise Analysis",
        "Athlete-wise Analysis",
    ),
)


if user_menu == "Medal Tally":
    st.sidebar.header("Medal Tally")
    years, countries = helper.country_year_list(df)

    selected_year = st.sidebar.selectbox("Select Year", years)
    selected_country = st.sidebar.selectbox("Select Country", countries)

    medal_result = helper.fetch_medal_tally(df, selected_year, selected_country)

    if selected_year == "Overall" and selected_country == "Overall":
        st.title("Overall Medal Tally")
    elif selected_year != "Overall" and selected_country == "Overall":
        st.title(f"Medal Tally of {selected_year} Olympics")
    elif selected_year == "Overall":
        st.title(f"Medal Tally of {selected_country}")
    else:
        st.title(f"Medal Tally of {selected_country} in {selected_year} Olympics")

    if medal_result.empty:
        st.info("No medal records were found for this selection.")
    else:
        st.dataframe(medal_result, use_container_width=True)


elif user_menu == "Overall Analysis":
    editions = df["Year"].nunique()
    events = df["Event"].nunique()
    athletes = df["Name"].nunique()
    sports = df["Sport"].nunique()
    cities = df["City"].nunique()
    nations = df["region"].nunique()

    st.title("Top Statistics")
    columns = st.columns(3)
    for column, label, value in zip(
        columns,
        ["Editions", "Cities", "Sports"],
        [editions, cities, sports],
    ):
        with column:
            st.header(label)
            st.title(f"{value:,}")

    columns = st.columns(3)
    for column, label, value in zip(
        columns,
        ["Events", "Nations", "Athletes"],
        [events, nations, athletes],
    ):
        with column:
            st.header(label)
            st.title(f"{value:,}")

    chart_specs = [
        (
            "Participating Nations Over the Years",
            helper.participating_nations_over_time(df, "region"),
            "No. of Countries",
        ),
        (
            "Events Over the Years",
            helper.events_over_time(df, "Event"),
            "No. of Events",
        ),
        (
            "Athletes Over the Years",
            helper.athletes_over_time(df, "Name"),
            "No. of Athletes",
        ),
    ]

    for title, chart_data, y_column in chart_specs:
        st.subheader(title)
        if chart_data.empty:
            st.info("Not enough data is available to draw this chart.")
        else:
            fig = px.line(
                chart_data,
                x="Edition",
                y=y_column,
                markers=True,
                labels={"Edition": "Olympic Year", y_column: y_column},
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Number of Events Over Time (Every Sport)")
    heatmap_data = (
        df.drop_duplicates(["Year", "Sport", "Event"])
        .pivot_table(
            index="Sport",
            columns="Year",
            values="Event",
            aggfunc="count",
            fill_value=0,
        )
    )
    if heatmap_data.empty:
        st.info("Not enough data is available to draw the events heatmap.")
    else:
        fig, ax = plt.subplots(figsize=(18, max(6, len(heatmap_data) * 0.35)))
        sns.heatmap(heatmap_data, annot=True, fmt="g", cmap="coolwarm", ax=ax)
        ax.set_xlabel("Year")
        ax.set_ylabel("Sport")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Most Successful Athletes")
    sport_options = ["Overall"] + sorted(df["Sport"].dropna().unique().tolist())
    selected_sport = st.selectbox("Select Sport", sport_options)
    successful_athletes = helper.most_successful(df, selected_sport)
    if successful_athletes.empty:
        st.info("No medal-winning athletes were found.")
    else:
        st.dataframe(successful_athletes, use_container_width=True)


elif user_menu == "Country-wise Analysis":
    st.sidebar.title("Country-wise Analysis")
    country_list = sorted(df["region"].dropna().unique().tolist())

    if not country_list:
        st.warning("No country/region names are available in the data.")
        st.stop()

    selected_country = st.sidebar.selectbox("Select Country", country_list)
    country_data = helper.yearwise_medal_tally(df, selected_country)

    st.title(f"{selected_country} Medal Tally Over the Years")
    if country_data.empty:
        st.info("No medal records were found for this country.")
    else:
        fig = px.line(
            country_data,
            x="Year",
            y="Medal",
            markers=True,
            labels={"Medal": "Number of Medals"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Sports in Which {selected_country} Won Medals")
    heatmap_data = helper.country_event_heatmap(df, selected_country)
    if heatmap_data.empty:
        st.info("No medal data is available for the heatmap.")
    else:
        fig, ax = plt.subplots(
            figsize=(18, max(5, len(heatmap_data) * 0.35))
        )
        sns.heatmap(heatmap_data, annot=True, fmt="g", cmap="coolwarm", ax=ax)
        ax.set_xlabel("Year")
        ax.set_ylabel("Sport")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader(f"Top 10 Athletes of {selected_country}")
    top_athletes = helper.countrywise_most_successful(df, selected_country)
    if top_athletes.empty:
        st.info("No medal-winning athletes were found for this country.")
    else:
        st.dataframe(top_athletes, use_container_width=True)


elif user_menu == "Athlete-wise Analysis":
    st.title("Distribution of Age")

    # Build one combined dataset and use a histogram. Unlike KDE-based
    # distplots, histograms remain valid for small or single-value groups.
    age_df = df.dropna(subset=["Age"]).copy()
    age_df["Age Group"] = age_df["Medal"].map(
        {"Gold": "Gold Medalist", "Silver": "Silver Medalist", "Bronze": "Bronze Medalist"}
    ).fillna("Overall / No Medal")

    if age_df.empty:
        st.info("Age information is not available.")
    else:
        fig = px.histogram(
            age_df,
            x="Age",
            color="Age Group",
            histnorm="probability density",
            barmode="overlay",
            opacity=0.55,
            nbins=30,
            title="Age Distribution by Medal Category",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Age Distribution Across Sports (Gold Medalists)")
    gold_age_df = df.loc[
        df["Medal"].eq("Gold") & df["Age"].notna(),
        ["Sport", "Age"],
    ].copy()

    if gold_age_df.empty:
        st.info("No gold-medalist age data is available.")
    else:
        # Exclude sports with fewer than two observations to avoid misleading
        # distributions for tiny samples.
        sport_counts = gold_age_df.groupby("Sport")["Age"].count()
        eligible_sports = sport_counts[sport_counts >= 2].index
        gold_age_df = gold_age_df[gold_age_df["Sport"].isin(eligible_sports)]

        if gold_age_df.empty:
            st.info("There are not enough gold-medalist age records per sport.")
        else:
            fig = px.box(
                gold_age_df,
                x="Sport",
                y="Age",
                points=False,
                title="Gold Medalist Ages by Sport",
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Height vs Weight")
    sport_options = ["Overall"] + sorted(df["Sport"].dropna().unique().tolist())
    selected_sport = st.selectbox("Select Sport", sport_options)
    height_weight_df = helper.weight_v_height(df, selected_sport)

    if height_weight_df.empty:
        st.info("No height and weight records are available for this selection.")
    else:
        fig = px.scatter(
            height_weight_df,
            x="Weight",
            y="Height",
            color="Medal",
            symbol="Sex",
            hover_name="Name",
            opacity=0.7,
            title="Athlete Height vs Weight",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Men vs Women Participation Over the Years")
    participation_df = helper.men_vs_women(df)
    if participation_df.empty:
        st.info("Participation data is not available.")
    else:
        fig = px.line(
            participation_df,
            x="Year",
            y=["Male", "Female"],
            markers=True,
            labels={"value": "Number of Athletes", "variable": "Sex"},
        )
        st.plotly_chart(fig, use_container_width=True)
