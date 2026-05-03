from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "netflix_titles.csv"
CHARTS_DIR = BASE_DIR / "images"

PERIOD_BINS = [0, 1999, 2009, 2015, 2018, 2021]
PERIOD_LABELS = ["до 2000", "2000-2009", "2010-2015", "2016-2018", "2019-2021"]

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


def save_chart(fig: plt.Figure, name: str) -> None:
    CHARTS_DIR.mkdir(exist_ok=True)
    path = CHARTS_DIR / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {path.relative_to(BASE_DIR)}")


def setup_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font="DejaVu Sans",
        rc={
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "figure.titlesize": 16,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        },
    )


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
    df["period"] = pd.cut(
        df["release_year"],
        bins=PERIOD_BINS,
        labels=PERIOD_LABELS,
        include_lowest=True,
    )

    duration_number = df["duration"].str.extract(r"(\d+)")[0].astype(float)
    df["movie_minutes"] = np.where(df["type"].eq("Movie"), duration_number, np.nan)
    df["tv_seasons"] = np.where(df["type"].eq("TV Show"), duration_number, np.nan)
    df["rating_score"] = df["rating"].map(RATING_SCORE)
    return df


def explode_people_or_categories(df: pd.DataFrame, column: str) -> pd.DataFrame:
    exploded = df.dropna(subset=[column]).copy()
    exploded[column] = exploded[column].str.split(", ")
    exploded = exploded.explode(column)
    exploded[column] = exploded[column].str.strip()
    exploded = exploded[exploded[column].ne("")]
    return exploded


def explode_countries(df: pd.DataFrame) -> pd.DataFrame:
    exploded = explode_people_or_categories(df, "country")
    exploded["country_clean"] = exploded["country"]
    return exploded


def dominant_project_country(df: pd.DataFrame, column: str, names: pd.Series) -> dict[str, str]:
    people = explode_people_or_categories(df.dropna(subset=[column, "country"]), column)
    people = people[people[column].isin(names)]
    people_countries = explode_countries(people)

    country_counts = (
        people_countries.groupby([column, "country_clean"], observed=False)
        .size()
        .rename("projects")
        .reset_index()
        .sort_values([column, "projects"], ascending=[True, False])
    )
    top_countries = country_counts.groupby(column, observed=False).head(1)
    return dict(zip(top_countries[column], top_countries["country_clean"]))


def chart_duration_by_year(df: pd.DataFrame) -> None:
    movie_trend = (
        df.dropna(subset=["movie_minutes"])
        .groupby("release_year")
        .agg(avg_minutes=("movie_minutes", "mean"), projects=("show_id", "count"))
        .query("projects >= 3")
        .rolling(5, min_periods=1)
        .mean()
        .reset_index()
    )
    tv_trend = (
        df.dropna(subset=["tv_seasons"])
        .groupby("release_year")
        .agg(avg_seasons=("tv_seasons", "mean"), projects=("show_id", "count"))
        .query("projects >= 3")
        .rolling(5, min_periods=1)
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    sns.lineplot(data=movie_trend, x="release_year", y="avg_minutes", ax=axes[0], color="#2563eb", linewidth=2.5)
    axes[0].fill_between(movie_trend["release_year"], movie_trend["avg_minutes"], alpha=0.12, color="#2563eb")
    axes[0].set_title("Средняя длительность фильмов")
    axes[0].set_xlabel("Год выпуска")
    axes[0].set_ylabel("Минуты, скользящее среднее 5 лет")

    sns.lineplot(data=tv_trend, x="release_year", y="avg_seasons", ax=axes[1], color="#dc2626", linewidth=2.5)
    axes[1].fill_between(tv_trend["release_year"], tv_trend["avg_seasons"], alpha=0.12, color="#dc2626")
    axes[1].set_title("Среднее число сезонов у сериалов")
    axes[1].set_xlabel("Год выпуска")
    axes[1].set_ylabel("Сезоны, скользящее среднее 5 лет")

    fig.suptitle("Изменение длительности проектов Netflix по годам")
    save_chart(fig, "01_duration_by_year.png")


def chart_country_distribution(country_df: pd.DataFrame) -> None:
    top_countries = country_df["country_clean"].value_counts().head(10).index
    period_country = country_df[country_df["country_clean"].isin(top_countries)]
    period_country = (
        period_country.groupby(["period", "country_clean"], observed=False)
        .size()
        .rename("projects")
        .reset_index()
    )
    period_totals = (
        country_df.groupby("period", observed=False).size().rename("period_total").reset_index()
    )
    period_country = period_country.merge(period_totals, on="period")
    period_country["share"] = period_country["projects"] / period_country["period_total"] * 100
    pivot = period_country.pivot(index="country_clean", columns="period", values="share").fillna(0)
    pivot = pivot.loc[top_countries]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot,
        cmap="YlGnBu",
        annot=True,
        fmt=".1f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Доля проектов в периоде, %"},
        ax=ax,
    )
    ax.set_title("Распределение проектов по странам и периодам")
    ax.set_xlabel("Период выпуска")
    ax.set_ylabel("Страна")
    save_chart(fig, "02_country_distribution_over_time.png")


def chart_top_names_by_period(df: pd.DataFrame, column: str, title: str, filename: str) -> None:
    exploded = explode_people_or_categories(df.dropna(subset=["period"]), column)
    top_per_period = (
        exploded.groupby(["period", column], observed=False)
        .size()
        .rename("projects")
        .reset_index()
        .sort_values(["period", "projects"], ascending=[True, False])
        .groupby("period", observed=False)
        .head(5)
    )
    selected_names = top_per_period[column].drop_duplicates()
    heatmap_data = (
        exploded[exploded[column].isin(selected_names)]
        .groupby([column, "period"], observed=False)
        .size()
        .rename("projects")
        .reset_index()
        .pivot(index=column, columns="period", values="projects")
        .fillna(0)
    )
    heatmap_data = heatmap_data.loc[selected_names]
    top_countries = dominant_project_country(df, column, selected_names)
    labels = [f"{name} ({top_countries.get(name, 'Unknown')})" for name in heatmap_data.index]
    heatmap_data.index = labels

    fig_height = max(7, 0.34 * len(heatmap_data))
    fig, ax = plt.subplots(figsize=(14, fig_height))
    sns.heatmap(
        heatmap_data,
        cmap="rocket_r",
        annot=True,
        fmt=".0f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Количество проектов"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Период выпуска")
    ax.set_ylabel("Имя и главная страна проектов")
    ax.tick_params(axis="y", labelsize=9)
    save_chart(fig, filename)


def chart_average_rating_by_country(country_df: pd.DataFrame) -> None:
    rated = country_df.dropna(subset=["period", "rating_score"]).copy()
    top_countries = rated["country_clean"].value_counts().head(10).index
    pivot = (
        rated[rated["country_clean"].isin(top_countries)]
        .groupby(["country_clean", "period"], observed=False)["rating_score"]
        .mean()
        .reset_index()
        .pivot(index="country_clean", columns="period", values="rating_score")
        .loc[top_countries]
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot,
        cmap="RdYlBu_r",
        annot=True,
        fmt=".1f",
        linewidths=0.6,
        linecolor="white",
        vmin=0,
        vmax=6,
        cbar_kws={"label": "Средний возрастной рейтинг: 0 - детский, 6 - 17+"},
        ax=ax,
    )
    ax.set_title("Изменение среднего возрастного рейтинга по странам")
    ax.set_xlabel("Период выпуска")
    ax.set_ylabel("Страна")
    save_chart(fig, "04_average_rating_by_country.png")


def chart_type_share_by_year(df: pd.DataFrame) -> None:
    type_counts = (
        df[df["release_year"].ge(2000)]
        .groupby(["release_year", "type"])
        .size()
        .rename("projects")
        .reset_index()
    )
    pivot = type_counts.pivot(index="release_year", columns="type", values="projects").fillna(0)
    share = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(
        share.index,
        share.get("Movie", pd.Series(0, index=share.index)),
        share.get("TV Show", pd.Series(0, index=share.index)),
        labels=["Фильмы", "Сериалы"],
        colors=["#2563eb", "#dc2626"],
        alpha=0.82,
    )
    ax.set_title("Как менялась доля фильмов и сериалов")
    ax.set_xlabel("Год выпуска")
    ax.set_ylabel("Доля проектов, %")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left")
    save_chart(fig, "06_type_share_by_year.png")


def chart_genre_distribution(df: pd.DataFrame) -> None:
    genres = explode_people_or_categories(df.dropna(subset=["period"]), "listed_in")
    top_genres = genres["listed_in"].value_counts().head(10).index
    genre_period = genres[genres["listed_in"].isin(top_genres)]
    genre_counts = (
        genre_period.groupby(["listed_in", "period"], observed=False)
        .size()
        .rename("projects")
        .reset_index()
    )
    period_totals = genres.groupby("period", observed=False).size().rename("period_total").reset_index()
    genre_counts = genre_counts.merge(period_totals, on="period")
    genre_counts["share"] = genre_counts["projects"] / genre_counts["period_total"] * 100
    pivot = genre_counts.pivot(index="listed_in", columns="period", values="share").fillna(0).loc[top_genres]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot,
        cmap="mako",
        annot=True,
        fmt=".1f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Доля жанровых тегов в периоде, %"},
        ax=ax,
    )
    ax.set_title("Динамика популярных жанров Netflix")
    ax.set_xlabel("Период выпуска")
    ax.set_ylabel("Жанр")
    save_chart(fig, "07_genre_distribution_over_time.png")


def chart_country_genre_diversity(df: pd.DataFrame) -> None:
    country_df = explode_countries(df.dropna(subset=["listed_in"]))
    country_projects = (
        country_df.groupby("country_clean", observed=False)["show_id"]
        .nunique()
        .rename("projects")
        .reset_index()
    )

    country_genres = explode_people_or_categories(country_df, "listed_in")
    genre_counts = (
        country_genres.groupby(["country_clean", "listed_in"], observed=False)
        .size()
        .rename("genre_projects")
        .reset_index()
    )
    genre_counts["country_total"] = genre_counts.groupby("country_clean", observed=False)["genre_projects"].transform("sum")
    genre_counts["genre_share"] = genre_counts["genre_projects"] / genre_counts["country_total"]
    genre_counts["shannon_part"] = -genre_counts["genre_share"] * np.log(genre_counts["genre_share"])

    diversity = (
        genre_counts.groupby("country_clean", observed=False)
        .agg(
            unique_genres=("listed_in", "nunique"),
            genre_diversity=("shannon_part", "sum"),
        )
        .reset_index()
        .merge(country_projects, on="country_clean")
        .query("projects >= 20")
        .sort_values("projects", ascending=False)
        .head(20)
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    scatter = ax.scatter(
        diversity["projects"],
        diversity["genre_diversity"],
        s=diversity["unique_genres"] * 18,
        c=diversity["unique_genres"],
        cmap="viridis",
        alpha=0.78,
        edgecolor="white",
        linewidth=0.8,
    )
    for row in diversity.itertuples():
        ax.annotate(
            row.country_clean,
            (row.projects, row.genre_diversity),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_xscale("log")
    ax.set_xlim(diversity["projects"].min() * 0.75, diversity["projects"].max() * 1.65)
    ax.set_title("Страны: количество проектов и разнообразие жанров")
    ax.set_xlabel("Количество проектов, логарифмическая шкала")
    ax.set_ylabel("Индекс жанрового разнообразия Шеннона")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Количество уникальных жанров")
    save_chart(fig, "08_country_genre_diversity.png")


def chart_adult_rating_by_genre(df: pd.DataFrame) -> None:
    genres = explode_people_or_categories(df.dropna(subset=["listed_in", "rating_score"]), "listed_in")
    genres["is_adult"] = genres["rating"].isin(["TV-MA", "R", "NC-17"])
    genre_rating = (
        genres.groupby("listed_in", observed=False)
        .agg(
            projects=("show_id", "count"),
            adult_share=("is_adult", "mean"),
            avg_rating=("rating_score", "mean"),
        )
        .query("projects >= 50")
        .sort_values("adult_share", ascending=False)
        .head(15)
        .reset_index()
    )
    genre_rating["adult_share"] *= 100

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(
        data=genre_rating,
        y="listed_in",
        x="adult_share",
        color="#8b3f65",
        ax=ax,
    )
    for row in genre_rating.itertuples():
        ax.text(row.adult_share + 1, row.Index, f"n={row.projects}", va="center", fontsize=9)
    ax.set_xlim(0, min(100, genre_rating["adult_share"].max() + 14))
    ax.set_title("Жанры, которые чаще получают взрослые возрастные рейтинги")
    ax.set_xlabel("Доля проектов с рейтингом TV-MA, R или NC-17, %")
    ax.set_ylabel("Жанр")
    save_chart(fig, "09_adult_rating_by_genre.png")


def main() -> None:
    setup_style()
    df = load_data()
    country_df = explode_countries(df)

    chart_duration_by_year(df)
    chart_country_distribution(country_df)
    chart_top_names_by_period(df, "cast", "Самые популярные актеры в разные периоды", "03_top_actors_by_period.png")
    chart_average_rating_by_country(country_df)
    chart_top_names_by_period(df, "director", "Самые популярные режиссеры в разные периоды", "05_top_directors_by_period.png")
    chart_type_share_by_year(df)
    chart_genre_distribution(df)
    chart_country_genre_diversity(df)
    chart_adult_rating_by_genre(df)


if __name__ == "__main__":
    main()
