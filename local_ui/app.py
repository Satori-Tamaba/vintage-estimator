import os
from pathlib import Path
from zipfile import BadZipFile

import streamlit as st
from PIL import Image

from vintage_estimator.api.pipeline import estimate
from vintage_estimator.api.runtime import initialize_catalog
from vintage_estimator.preprocessing import load_image


@st.cache_resource(show_spinner=False)
def load_catalog(directory):
    initialize_catalog(directory)
    return directory


def format_price(price):
    if price is None:
        return "Нет данных"
    return f"{price:,.0f}".replace(",", " ") + " ₽"


catalog = Path(os.environ.get("VINTAGE_CATALOG_DIR") or Path(__file__).resolve().parents[1] / "data")

st.set_page_config(page_title="Оценка антиквариата", page_icon="📷")
st.title("Оценка антиквариата по фото")

photo = st.file_uploader("Фото предмета", type=["jpg", "jpeg", "png", "webp"])
if photo is None:
    st.stop()

if photo.size > 10 * 1024 * 1024:
    st.error("Загрузите фото размером до 10 МБ.")
    st.stop()

try:
    image = load_image(photo)
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("Не удалось прочитать фото. Попробуйте другой файл.")
    st.stop()

st.image(image, width=320)
with st.form("estimate"):
    top_k = st.number_input("Количество аналогов", min_value=1, max_value=100, value=5)
    submitted = st.form_submit_button("Оценить фото", type="primary")

if not submitted:
    st.stop()

try:
    with st.spinner("Загружаем каталог и ищем аналоги…"):
        load_catalog(catalog)
        result = estimate(image, top_k=top_k)
except (OSError, ValueError, KeyError, EOFError, BadZipFile, RuntimeError) as exc:
    st.error("Не удалось оценить фото.")
    with st.expander("Подробности ошибки"):
        st.text(str(exc))
    st.stop()

category, price = st.columns(2)
category.metric("Категория по модели", result.item)
price.metric("Ориентировочная цена", format_price(result.price))
if result.price_range:
    low, high = result.price_range
    st.caption(f"Типичный диапазон: {format_price(low)} – {format_price(high)}")
if result.style:
    st.text(f"Стиль: {result.style} · уверенность {result.style_confidence:.0%}")
    if result.style_group:
        st.caption(f"Группа стиля: {result.style_group}")
    if result.style_candidates:
        candidates = ", ".join(
            f"{style} ({confidence:.0%})"
            for style, confidence in result.style_candidates
        )
        st.caption(f"Ближайшие стили: {candidates}")

st.subheader("Похожие лоты")
if not result.similar_items:
    st.info("В каталоге нет подходящих лотов.")

for item in result.similar_items:
    with st.container(border=True):
        st.text(item.title or f"Лот {item.item_id}")
        st.caption(f"{format_price(item.price)} · Сходство {item.score:.2f}")
        if item.image_url and item.image_url.startswith(("https://", "http://")):
            st.link_button("Фото лота", item.image_url)
