"""PY-C3R: панель над kino.db (films, views, restorations)."""
from enum import Enum
import sqlite3
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from google import genai
from pydantic import BaseModel, Field

DB = Path(__file__).parent / "kino.db"
KOD = "PY-C3R"
SLICE_OD, SLICE_DO = 1930, 1969
ROZDILNOSTI = ["2K", "4K", "8K"]
MODEL = "gemini-3.5-flash-lite"

st.set_page_config(page_title=f"{KOD} · Кіно", layout="wide")


# ---------- AI-частина: схема відповіді, інструкція, виклик моделі ----------

class Tonalnist(str, Enum):
    POZYTYVNYI = "позитивний"
    NEITRALNYI = "нейтральний"
    NEHATYVNYI = "негативний"


class Audytoria(str, Enum):
    VSIM = "всім"
    POCINOVUVACHAM = "поціновувачам"
    NIKOMU = "нікому"
    VAZHKO_SKAZATY = "важко сказати"


class MoyaAnaliz(BaseModel):
    pidstava: str = Field(description="дослівна цитата з відгуку, на якій ґрунтується висновок")
    tonalnist: Tonalnist
    audytoria: Audytoria = Field(
        description="кому автор радить фільм; «важко сказати», якщо з тексту не зрозуміло",
    )
    temy: list[str] = Field(
        min_length=2, max_length=4,
        description="2-4 теми, яких торкається відгук",
    )
    mistyt_spoiler: bool = Field(
        description="чи розкриває відгук сюжетні повороти",
    )


SYSTEM = """Ти аналітик відгуків про фільми. Працюєш українською.
Спирайся тільки на текст відгуку. Якщо оцінки в тексті немає — поверни null.
Жодних пояснень поза полями схеми."""


@st.cache_resource                       # клієнт — ресурс, а не дані
def klijent():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def analiz_moya(text: str) -> MoyaAnaliz | None:
    """Повертає розібраний об'єкт або None — але ніколи не кидає виняток."""
    try:
        resp = klijent().models.generate_content(
            model=MODEL,
            contents=f"Відгук про фільм:\n{text}",
            config={
                "system_instruction": SYSTEM,
                "response_mime_type": "application/json",
                "response_schema": MoyaAnaliz,
                "temperature": 0.0,
                "max_output_tokens": 400,
            },
        )
        return resp.parsed
    except Exception:
        return None


# ---------- База даних ----------

@st.cache_resource
def zyednannya() -> sqlite3.Connection:
    conn = sqlite3.connect(DB, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@st.cache_data
def dovidnyky():
    conn = zyednannya()
    rik_min, rik_max = conn.execute("SELECT MIN(year), MAX(year) FROM films").fetchone()
    rezhysery = [r[0] for r in conn.execute(
        "SELECT DISTINCT director FROM films ORDER BY director")]
    filmy = {r[0]: f"{r[1]} ({r[2]})" for r in conn.execute(
        "SELECT id, title, year FROM films ORDER BY title")}
    return rik_min, rik_max, rezhysery, filmy


def umova(rik_vid, rik_do, rezhysery):
    """Спільна умова WHERE. У тексті лише знаки ?, самі значення йдуть параметрами."""
    tekst = "f.year BETWEEN ? AND ?"
    params = [rik_vid, rik_do]
    if rezhysery:
        tekst += f" AND f.director IN ({', '.join('?' * len(rezhysery))})"
        params.extend(rezhysery)
    return tekst, params


@st.cache_data
def vybirka(rik_vid, rik_do, rezhysery):
    where, params = umova(rik_vid, rik_do, rezhysery)
    zapyt = f"""
    SELECT f.title, f.year, f.year / 10 * 10 AS decade, f.director, f.duration_min,
           COALESCE(v.glyadachiv, 0) AS glyadachiv
    FROM films AS f
    LEFT JOIN (SELECT film_id, SUM(viewers) AS glyadachiv
               FROM views GROUP BY film_id) AS v ON v.film_id = f.id
    WHERE {where}
    ORDER BY f.title
    """
    return pd.read_sql(zapyt, zyednannya(), params=params)


@st.cache_data
def ryadky_restavratsiy(rik_vid, rik_do, rezhysery):
    where, params = umova(rik_vid, rik_do, rezhysery)
    zapyt = f"""
    SELECT r.id, f.title, f.year, r.studio, r.finished_on, r.resolution
    FROM restorations AS r
    JOIN films AS f ON f.id = r.film_id
    WHERE {where}
    ORDER BY r.finished_on
    """
    return pd.read_sql(zapyt, zyednannya(), params=params)


# ---------- Сторінка ----------

st.title(f"{KOD} · Кіно: панель над базою даних")

rik_min, rik_max, rezhysery_vsi, filmy_dict = dovidnyky()

if "dodano" not in st.session_state:
    st.session_state["dodano"] = 0
    st.session_state["ostanniy"] = None

with st.sidebar:
    st.header("Фільтри")
    rik = st.slider("Період років випуску", rik_min, rik_max, (SLICE_OD, SLICE_DO))
    obrani = st.multiselect("Режисери", rezhysery_vsi,
                            help="Порожній вибір — без фільтра")
    pokazaty = st.checkbox("Показати окремо рядки таблиці restorations")
    st.caption(f"Записів додано за цю вкладку: {st.session_state['dodano']}")

df = vybirka(rik[0], rik[1], tuple(obrani))

c1, c2 = st.columns(2)
c1.metric("Сумарна кількість глядачів (поточна вибірка)", int(df["glyadachiv"].sum()))
c2.metric("Фільмів у вибірці", len(df))

tab_dani, tab_grafiky, tab_forma, tab_ai = st.tabs(
    ["Дані", "Графіки", "Додати реставрацію", "Аналіз відгуку"]
)

with tab_dani:
    if df.empty:
        st.info("За цими фільтрами фільмів немає. Змініть фільтри в бічній панелі.")
    else:
        st.dataframe(df, width="stretch")
    if pokazaty:
        st.subheader("Рядки таблиці restorations")
        rest = ryadky_restavratsiy(rik[0], rik[1], tuple(obrani))
        if rest.empty:
            st.info("У цій вибірці немає жодної реставрації.")
        else:
            st.dataframe(rest, width="stretch")

with tab_grafiky:
    if df.empty:
        st.info("Немає даних для графіків: фільтри дали порожню вибірку.")
    else:
        st.subheader("Глядачі за десятиліттями")
        st.bar_chart(df.groupby("decade")["glyadachiv"].sum().rename(lambda d: f"{d}-ті"))

        st.subheader("Гістограма тривалості фільмів вибірки")
        trivalist = df["duration_min"].dropna()
        if trivalist.empty:
            st.info("У цій вибірці немає фільмів із відомою тривалістю.")
        else:
            fig, ax = plt.subplots()
            ax.hist(trivalist, bins=10)
            ax.set_xlabel("Тривалість, хв")
            ax.set_ylabel("Кількість фільмів")
            st.pyplot(fig)

with tab_forma:
    if st.session_state["ostanniy"]:
        st.success(f"Останній доданий запис: {st.session_state['ostanniy']}")

    with st.form("dodaty"):
        film_id = st.selectbox("Фільм", list(filmy_dict), format_func=lambda i: filmy_dict[i])
        studio = st.text_input("Студія")
        finished_on = st.date_input("Дата завершення", value=date(2024, 1, 1))
        resolution = st.selectbox("Роздільність", ROZDILNOSTI)
        nadislano = st.form_submit_button("Додати")

    if nadislano:
        if not studio.strip():
            st.error("Студія не може бути порожньою.")
        else:
            try:
                with zyednannya() as conn:
                    conn.execute(
                        "INSERT INTO restorations (film_id, studio, finished_on, resolution) "
                        "VALUES (?, ?, ?, ?)",
                        (film_id, studio.strip(), finished_on.isoformat(), resolution),
                    )
            except sqlite3.IntegrityError as exc:
                st.error(f"База не прийняла запис: {exc}")
            else:
                st.session_state["dodano"] += 1
                st.session_state["ostanniy"] = (
                    f"{filmy_dict[film_id]} — {studio.strip()}, {resolution}"
                )
                st.cache_data.clear()
                st.rerun()

with tab_ai:
    st.subheader("Аналіз відгуку")

    with st.form("vidhuk"):
        text = st.text_area("Ваш відгук про фільм")
        rozibraty = st.form_submit_button("Розібрати")

    if rozibraty and text.strip():
        with st.spinner("Модель читає відгук…"):
            r = analiz_moya(text)
        if r is None:
            st.warning("Не вдалося отримати розбір від моделі. "
                       "Решта застосунку працює як раніше — спробуйте пізніше.")
        else:
            st.metric("Тональність", r.tonalnist.value)
            st.write("**Підстава:**", f"«{r.pidstava}»")
            st.write("**Аудиторія:**", r.audytoria.value)
            st.write("**Теми:**", ", ".join(r.temy))
            st.write("**Містить спойлер:**", "так" if r.mistyt_spoiler else "ні")
    elif rozibraty:
        st.info("Спершу введіть текст відгуку.")
