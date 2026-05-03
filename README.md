![Главный экран дашборда](images/dashboard_main_screen.png)

Проект анализирует датасет `netflix_titles.csv`: фильмы и сериалы Netflix, страны производства, годы выпуска, актеров, режиссеров, возрастные рейтинги и жанры.

В датасете нет пользовательских оценок вроде IMDb. Колонка `rating` означает возрастную категорию (`TV-MA`, `PG-13`, `R` и т.д.), поэтому в запросе про средний рейтинг используется числовая шкала возрастной зрелости: от `0` для детского контента до `6` для `NC-17`.

В датасете также нет национальности актеров и режиссеров. Поэтому в блоках про людей страна в скобках означает не гражданство, а главную страну проектов, в которых этот человек чаще всего встречается.

## Как запустить

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

После запуска графики сохраняются в папку `images`.

## Интерактивный дашборд

В проекте также есть Streamlit-дашборд с Plotly-графиками:

```bash
streamlit run dashboard.py
```

## Подготовка данных

```python
df = pd.read_csv("netflix_titles.csv")
df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")

df["period"] = pd.cut(
    df["release_year"],
    bins=[0, 1999, 2009, 2015, 2018, 2021],
    labels=["до 2000", "2000-2009", "2010-2015", "2016-2018", "2019-2021"],
    include_lowest=True,
)

duration_number = df["duration"].str.extract(r"(\d+)")[0].astype(float)
df["movie_minutes"] = np.where(df["type"].eq("Movie"), duration_number, np.nan)
df["tv_seasons"] = np.where(df["type"].eq("TV Show"), duration_number, np.nan)
```

Для стран, актеров, режиссеров и жанров используется `explode`, потому что в одной строке часто перечислено несколько значений через запятую.

```python
exploded = df.dropna(subset=["country"]).copy()
exploded["country"] = exploded["country"].str.split(", ")
exploded = exploded.explode("country")
exploded["country"] = exploded["country"].str.strip()
```

## 1. Изменение длительности по годам

**Запрос**

```python
movie_trend = (
    df.dropna(subset=["movie_minutes"])
    .groupby("release_year")
    .agg(avg_minutes=("movie_minutes", "mean"), projects=("show_id", "count"))
    .query("projects >= 3")
    .rolling(5, min_periods=1)
    .mean()
)

tv_trend = (
    df.dropna(subset=["tv_seasons"])
    .groupby("release_year")
    .agg(avg_seasons=("tv_seasons", "mean"), projects=("show_id", "count"))
    .query("projects >= 3")
    .rolling(5, min_periods=1)
    .mean()
)
```

![Изменение длительности по годам](images/01_duration_by_year.png)

**Вывод:** средняя длительность фильмов в датасете постепенно снижается: до 2000 года она около `115` минут, а в 2019-2021 годах около `94` минут. Сериалы тоже становятся короче по структуре: вместо многосезонных проектов чаще встречаются проекты на 1-2 сезона.

## 2. Распределение проектов по странам во времени

**Запрос**

```python
country_df = df.dropna(subset=["country"]).copy()
country_df["country"] = country_df["country"].str.split(", ")
country_df = country_df.explode("country")
country_df["country"] = country_df["country"].str.strip()

top_countries = country_df["country"].value_counts().head(10).index
period_country = (
    country_df[country_df["country"].isin(top_countries)]
    .groupby(["period", "country"], observed=False)
    .size()
    .rename("projects")
    .reset_index()
)
```

![Распределение проектов по странам](images/02_country_distribution_over_time.png)

**Вывод:** США остаются главным источником контента во все периоды, но их доля снижается после старых релизов и колеблется примерно в диапазоне `32-40%` в 2010-х. Индия стабильно входит в топ-2/топ-3, а Великобритания, Канада и Франция заметно усиливаются в более новых периодах.

## 3. Самые популярные актеры в разные периоды

**Запрос**

```python
cast_df = df.dropna(subset=["cast", "period"]).copy()
cast_df["cast"] = cast_df["cast"].str.split(", ")
cast_df = cast_df.explode("cast")
cast_df["cast"] = cast_df["cast"].str.strip()

top_actors = (
    cast_df.groupby(["period", "cast"], observed=False)
    .size()
    .rename("projects")
    .reset_index()
    .sort_values(["period", "projects"], ascending=[True, False])
    .groupby("period", observed=False)
    .head(5)
)

actor_countries = (
    cast_df.dropna(subset=["country"])
    .assign(country=cast_df["country"].str.split(", "))
    .explode("country")
    .groupby(["cast", "country"], observed=False)
    .size()
    .rename("projects")
    .reset_index()
    .sort_values(["cast", "projects"], ascending=[True, False])
    .groupby("cast", observed=False)
    .head(1)
)
```

![Самые популярные актеры по периодам](images/03_top_actors_by_period.png)

**Вывод:** до середины 2010-х топ актеров почти полностью связан с проектами из Индии: Shah Rukh Khan, Anupam Kher, Kareena Kapoor, Julie Tejwani, Rajesh Kava и другие. После 2016 года картина становится более международной: появляются японские актеры озвучки, американские и канадские актеры, а в 2019-2021 годах заметны США и Канада. Это показывает, что Netflix постепенно смещается от сильного индийского кластера в сторону более широкой международной витрины, особенно за счет анимации, детского контента, стендапа и сериалов.

## 4. Средний возрастной рейтинг по странам во времени

**Запрос**

```python
rating_score = {
    "TV-Y": 0, "TV-G": 1, "G": 1, "TV-Y7": 2, "TV-Y7-FV": 2,
    "PG": 3, "TV-PG": 3, "PG-13": 4, "TV-14": 4,
    "R": 5, "TV-MA": 5, "NC-17": 6,
}

country_df["rating_score"] = country_df["rating"].map(rating_score)

avg_rating = (
    country_df.dropna(subset=["rating_score"])
    .groupby(["country", "period"], observed=False)["rating_score"]
    .mean()
    .reset_index()
)
```

![Средний возрастной рейтинг по странам](images/04_average_rating_by_country.png)

**Вывод:** большинство крупных стран держатся около уровня `4`, то есть рядом с `PG-13`/`TV-14`. Испания и Мексика выглядят более взрослыми по возрастной шкале в новых периодах, а Канада в 2019-2021 годах заметно мягче из-за большей доли семейного и детского контента.

## 5. Самые популярные режиссеры в разные периоды

**Запрос**

```python
directors_df = df.dropna(subset=["director", "period"]).copy()
directors_df["director"] = directors_df["director"].str.split(", ")
directors_df = directors_df.explode("director")
directors_df["director"] = directors_df["director"].str.strip()

top_directors = (
    directors_df.groupby(["period", "director"], observed=False)
    .size()
    .rename("projects")
    .reset_index()
    .sort_values(["period", "projects"], ascending=[True, False])
    .groupby("period", observed=False)
    .head(5)
)

director_countries = (
    directors_df.dropna(subset=["country"])
    .assign(country=directors_df["country"].str.split(", "))
    .explode("country")
    .groupby(["director", "country"], observed=False)
    .size()
    .rename("projects")
    .reset_index()
    .sort_values(["director", "projects"], ascending=[True, False])
    .groupby("director", observed=False)
    .head(1)
)
```

![Самые популярные режиссеры по периодам](images/05_top_directors_by_period.png)

**Вывод:** по режиссерам видно больше страновых центров, чем по актерам. В старом периоде выделяются Египет, Индия и США; в 2000-х появляются Япония и США; в 2010-х заметны Индия, Турция, Филиппины и США. В 2016-2018 годах особенно сильны мексиканские проекты Jan Suter и Raul Campos, а в 2019-2021 годах рядом с США и Индией появляются Колумбия и проекты без указанной страны. Это хорошо показывает, что каталог Netflix растет не только через Голливуд, но и через региональные производственные кластеры.

## 6. Дополнительный запрос: доля фильмов и сериалов

**Запрос**

```python
type_counts = (
    df[df["release_year"].ge(2000)]
    .groupby(["release_year", "type"])
    .size()
    .rename("projects")
    .reset_index()
)

type_share = (
    type_counts.pivot(index="release_year", columns="type", values="projects")
    .fillna(0)
    .pipe(lambda table: table.div(table.sum(axis=1), axis=0) * 100)
)
```

![Доля фильмов и сериалов](images/06_type_share_by_year.png)

**Вывод:** после 2017 года доля сериалов быстро растет. В 2021 году сериалы уже занимают около `53%` релизов датасета, то есть становятся не дополнением к фильмам, а равной или даже ведущей частью каталога.

## 7. Дополнительный запрос: динамика жанров

**Запрос**

```python
genres_df = df.dropna(subset=["listed_in", "period"]).copy()
genres_df["listed_in"] = genres_df["listed_in"].str.split(", ")
genres_df = genres_df.explode("listed_in")
genres_df["listed_in"] = genres_df["listed_in"].str.strip()

top_genres = genres_df["listed_in"].value_counts().head(10).index
genre_period = (
    genres_df[genres_df["listed_in"].isin(top_genres)]
    .groupby(["listed_in", "period"], observed=False)
    .size()
    .rename("projects")
    .reset_index()
)
```

![Динамика жанров](images/07_genre_distribution_over_time.png)

**Вывод:** международные фильмы, драмы и комедии остаются самыми устойчивыми жанровыми группами. В новых периодах заметно растут `International TV Shows` и `TV Dramas`, что совпадает с общим ростом доли сериалов.

## 8. Дополнительный запрос: страны по количеству проектов и разнообразию жанров

**Запрос**

```python
country_df = df.dropna(subset=["country", "listed_in"]).copy()
country_df["country"] = country_df["country"].str.split(", ")
country_df = country_df.explode("country")
country_df["country"] = country_df["country"].str.strip()

country_projects = (
    country_df.groupby("country", observed=False)["show_id"]
    .nunique()
    .rename("projects")
    .reset_index()
)

country_genres = country_df.copy()
country_genres["listed_in"] = country_genres["listed_in"].str.split(", ")
country_genres = country_genres.explode("listed_in")
country_genres["listed_in"] = country_genres["listed_in"].str.strip()

genre_counts = (
    country_genres.groupby(["country", "listed_in"], observed=False)
    .size()
    .rename("genre_projects")
    .reset_index()
)
genre_counts["country_total"] = genre_counts.groupby("country")["genre_projects"].transform("sum")
genre_counts["genre_share"] = genre_counts["genre_projects"] / genre_counts["country_total"]
genre_counts["shannon_part"] = -genre_counts["genre_share"] * np.log(genre_counts["genre_share"])

country_diversity = (
    genre_counts.groupby("country", observed=False)
    .agg(
        unique_genres=("listed_in", "nunique"),
        genre_diversity=("shannon_part", "sum"),
    )
    .reset_index()
    .merge(country_projects, on="country")
)
```

![Страны по количеству проектов и разнообразию жанров](images/08_country_genre_diversity.png)

**Вывод:** США лидируют и по количеству проектов (`3689`), и по разнообразию жанров (`42` уникальных жанра, индекс Шеннона около `3.22`). Но большое количество проектов не всегда означает максимальное разнообразие: Индия имеет очень крупный каталог (`1046` проектов), но более низкий индекс разнообразия (`2.23`), потому что контент сильнее сконцентрирован вокруг нескольких жанровых групп. Австралия, Канада и Великобритания выглядят особенно разнообразными относительно размера каталога.

## 9. Дополнительный запрос: жанры со взрослыми возрастными рейтингами

**Запрос**

```python
genres_df = df.dropna(subset=["listed_in", "rating"]).copy()
genres_df["listed_in"] = genres_df["listed_in"].str.split(", ")
genres_df = genres_df.explode("listed_in")
genres_df["listed_in"] = genres_df["listed_in"].str.strip()

genres_df["is_adult"] = genres_df["rating"].isin(["TV-MA", "R", "NC-17"])

adult_genres = (
    genres_df.groupby("listed_in", observed=False)
    .agg(
        projects=("show_id", "count"),
        adult_share=("is_adult", "mean"),
    )
    .query("projects >= 50")
    .sort_values("adult_share", ascending=False)
)
adult_genres["adult_share"] *= 100
```

![Жанры со взрослыми рейтингами](images/09_adult_rating_by_genre.png)

**Вывод:** чаще всего взрослые рейтинги получают `Stand-Up Comedy` (`88%` проектов), `TV Horror` (`76%`), `Spanish-Language TV Shows` (`75%`), `Crime TV Shows` (`75%`) и `Horror Movies` (`73%`). Это логично: стендап чаще маркируется как взрослый из-за языка и тем, а хоррор, криминальные шоу и триллеры чаще содержат насилие, напряженные сцены и взрослую драматургию.
