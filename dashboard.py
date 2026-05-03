from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "netflix_titles.csv"

RATING_SCORE = {
    "TV-Y": 0,
    "TV-G": 1,
    "G": 1,
    "TV-Y7": 2,
    "TV-Y7-FV": 2,
    "PG": 3,
    "TV-PG": 3,
    "PG-13": 4,
    "TV-14": 4,
    "R": 5,
    "TV-MA": 5,
    "NC-17": 6,
}

RATING_LABELS = {
    0: "детский",
    1: "для всех",
    2: "7+",
    3: "семейный",
    4: "подростковый",
    5: "взрослый",
    6: "17+",
}

TYPE_COLORS = {
    "Movie": "#2563eb",
    "TV Show": "#dc2626",
}


def split_values(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
    df["rating_score"] = df["rating"].map(RATING_SCORE)
    df["country_list"] = df["country"].apply(split_values)
    df["genre_list"] = df["listed_in"].apply(split_values)
    df["cast_list"] = df["cast"].apply(split_values)
    df["director_list"] = df["director"].apply(split_values)
    return df


def explode_column(df: pd.DataFrame, source_column: str, output_column: str) -> pd.DataFrame:
    exploded = df.copy()
    exploded[output_column] = exploded[source_column]
    exploded = exploded.explode(output_column)
    exploded = exploded.dropna(subset=[output_column])
    exploded = exploded[exploded[output_column].ne("")]
    return exploded


def filter_by_list(df: pd.DataFrame, column: str, selected: list[str]) -> pd.DataFrame:
    if not selected:
        return df
    selected_set = set(selected)
    return df[df[column].apply(lambda values: bool(selected_set.intersection(values)))]


def apply_filters(
    df: pd.DataFrame,
    year_range: tuple[int, int],
    selected_types: list[str],
    selected_countries: list[str],
    selected_genres: list[str],
) -> pd.DataFrame:
    filtered = df[df["release_year"].between(year_range[0], year_range[1])].copy()
    if selected_types:
        filtered = filtered[filtered["type"].isin(selected_types)]
    filtered = filter_by_list(filtered, "country_list", selected_countries)
    filtered = filter_by_list(filtered, "genre_list", selected_genres)
    return filtered


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-title">{title}</div>
            <div class="insight-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def fig_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=58, b=32),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", size=13, color="#17202a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def top_items(df: pd.DataFrame, list_column: str, output_column: str, limit: int = 5) -> pd.DataFrame:
    exploded = explode_column(df, list_column, output_column)
    return (
        exploded.groupby(output_column, observed=False)["show_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(limit)
        .reset_index(name="projects")
    )


def country_diversity(df: pd.DataFrame, min_projects: int = 20) -> pd.DataFrame:
    countries = explode_column(df[df["country_list"].map(bool)], "country_list", "country")
    projects = (
        countries.groupby("country", observed=False)["show_id"]
        .nunique()
        .rename("projects")
        .reset_index()
    )
    ratings = (
        countries.groupby("country", observed=False)["rating_score"]
        .mean()
        .rename("avg_rating")
        .reset_index()
    )

    country_genres = explode_column(countries[countries["genre_list"].map(bool)], "genre_list", "genre")
    genre_counts = (
        country_genres.groupby(["country", "genre"], observed=False)["show_id"]
        .nunique()
        .rename("genre_projects")
        .reset_index()
    )
    genre_counts["country_total"] = genre_counts.groupby("country", observed=False)["genre_projects"].transform("sum")
    genre_counts["genre_share"] = genre_counts["genre_projects"] / genre_counts["country_total"]
    genre_counts["shannon_part"] = -genre_counts["genre_share"] * np.log(genre_counts["genre_share"])

    diversity = (
        genre_counts.groupby("country", observed=False)
        .agg(
            unique_genres=("genre", "nunique"),
            genre_diversity=("shannon_part", "sum"),
        )
        .reset_index()
        .merge(projects, on="country", how="left")
        .merge(ratings, on="country", how="left")
        .query("projects >= @min_projects")
    )

    top_genres = (
        genre_counts.sort_values(["country", "genre_projects"], ascending=[True, False])
        .groupby("country", observed=False)
        .head(1)[["country", "genre"]]
        .rename(columns={"genre": "top_genre"})
    )
    return diversity.merge(top_genres, on="country", how="left")


def adult_genres(df: pd.DataFrame, min_projects: int = 30) -> pd.DataFrame:
    genres = explode_column(df[df["genre_list"].map(bool)], "genre_list", "genre")
    genres["is_adult"] = genres["rating"].isin(["TV-MA", "R", "NC-17"])
    return (
        genres.groupby("genre", observed=False)
        .agg(
            projects=("show_id", "nunique"),
            adult_share=("is_adult", "mean"),
            avg_rating=("rating_score", "mean"),
        )
        .query("projects >= @min_projects")
        .sort_values("adult_share", ascending=False)
        .reset_index()
    )


def get_selected_country(chart_state: object) -> str | None:
    try:
        points = chart_state.selection.points
    except AttributeError:
        if isinstance(chart_state, dict):
            points = chart_state.get("selection", {}).get("points", [])
        else:
            points = []
    if not points:
        return None
    point = points[0]
    customdata = point.get("customdata") if isinstance(point, dict) else None
    if customdata:
        return customdata[0]
    return point.get("hovertext") if isinstance(point, dict) else None


def profile_for_country(df: pd.DataFrame, country: str) -> pd.DataFrame:
    return df[df["country_list"].apply(lambda values: country in values)]


def profile_for_genre(df: pd.DataFrame, genre: str) -> pd.DataFrame:
    return df[df["genre_list"].apply(lambda values: genre in values)]


def compact_names(df: pd.DataFrame, column: str, output_column: str, limit: int = 4) -> str:
    items = top_items(df, column, output_column, limit)
    if items.empty:
        return "нет данных"
    return ", ".join(items[output_column].tolist())


def rating_text(value: float) -> str:
    if pd.isna(value):
        return "нет данных"
    rounded = int(round(value))
    return f"{value:.1f} ({RATING_LABELS.get(rounded, 'смешанный')})"


def render_catalog_overview(df: pd.DataFrame) -> None:
    st.subheader("1. Обзор каталога")
    total_projects = df["show_id"].nunique()
    type_counts = df.groupby("type", observed=False)["show_id"].nunique().reset_index(name="projects")
    movie_share = 0
    if total_projects:
        movie_count = type_counts.loc[type_counts["type"].eq("Movie"), "projects"].sum()
        movie_share = movie_count / total_projects * 100

    years = f"{int(df['release_year'].min())}-{int(df['release_year'].max())}" if total_projects else "нет данных"
    avg_rating = df["rating_score"].mean()
    top_countries = top_items(df, "country_list", "country", 5)
    top_genres = top_items(df, "genre_list", "genre", 5)

    card_cols = st.columns(6)
    with card_cols[0]:
        metric_card("Проекты", f"{total_projects:,}".replace(",", " "), "уникальных title")
    with card_cols[1]:
        metric_card("Фильмы", f"{movie_share:.0f}%", "доля Movie")
    with card_cols[2]:
        metric_card("Годы", years, "release_year")
    with card_cols[3]:
        metric_card("Топ-страна", top_countries.iloc[0]["country"] if not top_countries.empty else "нет данных")
    with card_cols[4]:
        metric_card("Топ-жанр", top_genres.iloc[0]["genre"] if not top_genres.empty else "нет данных")
    with card_cols[5]:
        metric_card("Возрастной рейтинг", rating_text(avg_rating), "средняя шкала")

    left, right = st.columns([0.95, 1.45])
    with left:
        donut = px.pie(
            type_counts,
            names="type",
            values="projects",
            hole=0.62,
            color="type",
            color_discrete_map=TYPE_COLORS,
            title="Movie vs TV Show",
        )
        donut.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_layout(donut, 360), width="stretch")

    with right:
        releases = (
            df.groupby("release_year", observed=False)["show_id"]
            .nunique()
            .reset_index(name="projects")
            .sort_values("release_year")
        )
        area = px.area(
            releases,
            x="release_year",
            y="projects",
            title="Количество релизов по годам",
            markers=True,
        )
        area.update_traces(line=dict(color="#16a34a"), fillcolor="rgba(22, 163, 74, 0.18)")
        area.update_xaxes(title="Год")
        area.update_yaxes(title="Проекты")
        st.plotly_chart(fig_layout(area, 360), width="stretch")

    st.caption(
        "Идея блока: каталог Netflix в датасете ускоренно растет в 2010-х, а баланс постепенно смещается от фильмов к сериалам."
    )


def render_geography(df: pd.DataFrame) -> str | None:
    st.subheader("2. География и разнообразие")
    diversity = country_diversity(df)
    if diversity.empty:
        st.warning("Недостаточно данных для географического анализа после выбранных фильтров.")
        return None

    bubble = px.scatter(
        diversity.sort_values("projects", ascending=False).head(35),
        x="projects",
        y="genre_diversity",
        size="unique_genres",
        color="avg_rating",
        hover_name="country",
        custom_data=["country", "projects", "unique_genres", "top_genre", "avg_rating"],
        color_continuous_scale="RdYlBu_r",
        size_max=48,
        log_x=True,
        title="Количество проектов vs жанровое разнообразие",
        labels={
            "projects": "Количество проектов",
            "genre_diversity": "Индекс разнообразия Шеннона",
            "unique_genres": "Уникальные жанры",
            "avg_rating": "Средний рейтинг",
        },
    )
    bubble.update_traces(
        marker=dict(line=dict(width=1, color="white"), opacity=0.82),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Проекты: %{customdata[1]}<br>"
            "Уникальные жанры: %{customdata[2]}<br>"
            "Топ-жанр: %{customdata[3]}<br>"
            "Средний рейтинг: %{customdata[4]:.2f}<extra></extra>"
        ),
    )
    chart_state = st.plotly_chart(
        fig_layout(bubble, 520),
        width="stretch",
        key="country_bubble",
        on_select="rerun",
        selection_mode="points",
    )
    return get_selected_country(chart_state)


def render_timelines(df: pd.DataFrame) -> None:
    st.subheader("Timeline изменений каталога")
    type_tab, genre_tab = st.tabs(["Фильмы и сериалы", "Топ-жанры"])

    with type_tab:
        by_type = (
            df.groupby(["release_year", "type"], observed=False)["show_id"]
            .nunique()
            .reset_index(name="projects")
        )
        fig = px.area(
            by_type,
            x="release_year",
            y="projects",
            color="type",
            color_discrete_map=TYPE_COLORS,
            title="Stacked area: Movie / TV Show",
            labels={"release_year": "Год", "projects": "Проекты", "type": "Тип"},
        )
        st.plotly_chart(fig_layout(fig, 420), width="stretch")

    with genre_tab:
        genres = explode_column(df[df["genre_list"].map(bool)], "genre_list", "genre")
        top_genres = genres["genre"].value_counts().head(7).index
        by_genre = (
            genres[genres["genre"].isin(top_genres)]
            .groupby(["release_year", "genre"], observed=False)["show_id"]
            .nunique()
            .reset_index(name="projects")
        )
        fig = px.area(
            by_genre,
            x="release_year",
            y="projects",
            color="genre",
            title="Stacked area: топ-жанры",
            labels={"release_year": "Год", "projects": "Проекты", "genre": "Жанр"},
        )
        st.plotly_chart(fig_layout(fig, 420), width="stretch")


def render_country_genre_matrix(df: pd.DataFrame) -> None:
    st.subheader("Матрица страна × жанр")
    countries = explode_column(df[df["country_list"].map(bool)], "country_list", "country")
    country_order = countries["country"].value_counts().head(12).index
    genres = explode_column(countries[countries["genre_list"].map(bool)], "genre_list", "genre")
    genre_order = genres["genre"].value_counts().head(12).index
    matrix_source = genres[genres["country"].isin(country_order) & genres["genre"].isin(genre_order)]

    matrix = (
        matrix_source.groupby(["country", "genre"], observed=False)["show_id"]
        .nunique()
        .reset_index(name="projects")
        .pivot(index="country", columns="genre", values="projects")
        .fillna(0)
        .reindex(index=country_order, columns=genre_order)
    )
    shares = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100

    fig = px.imshow(
        shares,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="YlGnBu",
        title="Доля жанра внутри страны, %",
        labels=dict(x="Жанр", y="Страна", color="% внутри страны"),
    )
    fig.update_xaxes(tickangle=35)
    st.plotly_chart(fig_layout(fig, 560), width="stretch")


def render_profiles(df: pd.DataFrame, clicked_country: str | None) -> None:
    st.subheader("Профили страны и жанра")
    countries = sorted({country for values in df["country_list"] for country in values})
    genres = sorted({genre for values in df["genre_list"] for genre in values})
    default_country_index = countries.index(clicked_country) if clicked_country in countries else 0

    country_col, genre_col = st.columns(2)
    with country_col:
        country = st.selectbox(
            "Country profile",
            countries,
            index=default_country_index,
            help="Можно выбрать вручную или кликнуть точку на bubble chart выше.",
        )
        subset = profile_for_country(df, country)
        st.markdown(f"#### {country}")
        metric_card("Проекты", str(subset["show_id"].nunique()), "в выбранных фильтрах")
        metric_card("Средний рейтинг", rating_text(subset["rating_score"].mean()), "возрастная шкала")
        st.markdown(f"**Топ-жанры:** {compact_names(subset, 'genre_list', 'genre', 5)}")
        st.markdown(f"**Актеры:** {compact_names(subset, 'cast_list', 'actor', 5)}")
        st.markdown(f"**Режиссеры:** {compact_names(subset, 'director_list', 'director', 5)}")

    with genre_col:
        genre = st.selectbox("Genre profile", genres)
        subset = profile_for_genre(df, genre)
        st.markdown(f"#### {genre}")
        metric_card("Проекты", str(subset["show_id"].nunique()), "в выбранных фильтрах")
        metric_card("Средний рейтинг", rating_text(subset["rating_score"].mean()), "возрастная шкала")
        st.markdown(f"**Топ-страны:** {compact_names(subset, 'country_list', 'country', 5)}")
        type_mix = subset.groupby("type", observed=False)["show_id"].nunique().reset_index(name="projects")
        fig = px.pie(
            type_mix,
            names="type",
            values="projects",
            hole=0.58,
            color="type",
            color_discrete_map=TYPE_COLORS,
            title="Тип контента в жанре",
        )
        st.plotly_chart(fig_layout(fig, 260), width="stretch")


def render_insights(df: pd.DataFrame) -> None:
    st.subheader("Correlation cards")
    type_year = (
        df.groupby(["release_year", "type"], observed=False)["show_id"]
        .nunique()
        .reset_index(name="projects")
        .pivot(index="release_year", columns="type", values="projects")
        .fillna(0)
    )
    for content_type in ["Movie", "TV Show"]:
        if content_type not in type_year.columns:
            type_year[content_type] = 0
    type_year["total"] = type_year["Movie"] + type_year["TV Show"]
    type_year["tv_share"] = np.where(type_year["total"].gt(0), type_year["TV Show"] / type_year["total"] * 100, 0)
    statistically_stable_years = type_year[(type_year.index >= 2000) & (type_year["total"] >= 30)]
    overtook = statistically_stable_years[statistically_stable_years["TV Show"] > statistically_stable_years["Movie"]]
    overtook_text = (
        f"Сериалы обогнали фильмы в {int(overtook.index.min())} году: "
        f"{overtook.iloc[0]['tv_share']:.1f}% проектов были сериалами."
        if not overtook.empty
        else "В выбранной выборке сериалы не обгоняют фильмы в статистически устойчивых годах."
    )

    adult = adult_genres(df)
    adult_text = "Недостаточно данных по жанрам."
    if not adult.empty:
        row = adult.iloc[0]
        adult_text = f"{row['genre']} имеет самую высокую долю взрослых рейтингов: {row['adult_share'] * 100:.1f}%."

    diversity = country_diversity(df, min_projects=20)
    india_text = "Недостаточно данных для сравнения Индии."
    if "India" in diversity["country"].values:
        india = diversity[diversity["country"].eq("India")].iloc[0]
        richer = diversity[
            diversity["country"].isin(["United States", "Canada", "United Kingdom"])
            & diversity["genre_diversity"].gt(india["genre_diversity"])
        ]["country"].tolist()
        if richer:
            india_text = (
                f"India: {int(india['projects'])} проектов, но жанровое разнообразие ниже, чем у "
                f"{', '.join(richer)}."
            )

    cols = st.columns(3)
    with cols[0]:
        insight_card("Смена формата", overtook_text)
    with cols[1]:
        insight_card("Взрослые рейтинги", adult_text)
    with cols[2]:
        insight_card("Размер vs разнообразие", india_text)


def render_sidebar(df: pd.DataFrame) -> tuple[pd.DataFrame, tuple[int, int], list[str], list[str], list[str]]:
    min_year = int(df["release_year"].min())
    max_year = int(df["release_year"].max())
    st.sidebar.header("Фильтры")
    year_range = st.sidebar.slider("Годы выпуска", min_year, max_year, (min_year, max_year))
    selected_types = st.sidebar.multiselect("Тип проекта", sorted(df["type"].dropna().unique()), default=sorted(df["type"].dropna().unique()))
    countries = sorted({country for values in df["country_list"] for country in values})
    genres = sorted({genre for values in df["genre_list"] for genre in values})
    selected_countries = st.sidebar.multiselect("Страны", countries)
    selected_genres = st.sidebar.multiselect("Жанры", genres)
    filtered = apply_filters(df, year_range, selected_types, selected_countries, selected_genres)
    st.sidebar.caption(f"В выборке: {filtered['show_id'].nunique()} проектов")
    return filtered, year_range, selected_types, selected_countries, selected_genres


def main() -> None:
    st.set_page_config(
        page_title="Netflix Analysis Dashboard",
        page_icon="N",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.7rem;
            padding-bottom: 3rem;
        }
        .metric-card {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 14px 14px 12px;
            background: #ffffff;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
            min-height: 108px;
        }
        .metric-label {
            color: #64748b;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.02em;
            margin-bottom: 8px;
        }
        .metric-value {
            color: #111827;
            font-size: 1.35rem;
            font-weight: 760;
            line-height: 1.2;
            overflow-wrap: anywhere;
        }
        .metric-note {
            color: #64748b;
            font-size: 0.78rem;
            margin-top: 7px;
        }
        .insight-card {
            border-left: 4px solid #dc2626;
            border-radius: 8px;
            padding: 15px 16px;
            background: #fff7ed;
            min-height: 116px;
        }
        .insight-title {
            font-weight: 760;
            color: #111827;
            margin-bottom: 8px;
        }
        .insight-body {
            color: #374151;
            line-height: 1.45;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    df = load_data()
    filtered, _, _, _, _ = render_sidebar(df)

    st.title("Netflix Analysis Dashboard")
    st.caption(
        "Интерактивный обзор каталога Netflix: формат контента, география, жанровое разнообразие и возрастные рейтинги."
    )

    if filtered.empty:
        st.warning("После выбранных фильтров данных не осталось. Ослабьте фильтры в боковой панели.")
        return

    render_catalog_overview(filtered)
    render_insights(filtered)
    clicked_country = render_geography(filtered)
    render_timelines(filtered)
    render_country_genre_matrix(filtered)
    render_profiles(filtered, clicked_country)


if __name__ == "__main__":
    main()
