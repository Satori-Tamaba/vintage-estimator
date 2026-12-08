import os
from hashlib import sha256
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
        return "—"
    return f"{price:,.0f}".replace(",", " ") + " ₽"


catalog = Path(os.environ.get("VINTAGE_CATALOG_DIR") or Path(__file__).resolve().parents[1] / "data")

st.set_page_config(page_title="Оценка антиквариата", layout="wide")
style_css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.html(f"<style>{style_css}</style>")
st.title("Оценка антиквариата по фото")

input_column, result_column = st.columns([2, 3], gap="medium")
result_panel = result_column.container(border=True, key="result-panel")

with input_column.container(border=True, key="photo-panel"):
    st.header("Фото предмета", anchor=False)
    st.caption("JPG, PNG или WebP, до 10 МБ")
    photo = st.file_uploader(
        "Загрузить фото предмета",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    photo_key = sha256(photo.getbuffer()).digest() if photo is not None else None
    if photo_key != st.session_state.get("photo_key"):
        st.session_state.photo_key = photo_key
        st.session_state.pop("result", None)

    image = None
    if photo is not None and photo.size > 10 * 1024 * 1024:
        st.error("Загрузите фото размером до 10 МБ.")
    elif photo is not None:
        try:
            image = load_image(photo)
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Не удалось прочитать фото. Загрузите другой файл.")
        if image is not None:
            preview = Image.fromarray(image)
            preview.thumbnail((720, 220))
            st.image(preview)

    submitted = st.button("Оценить фото", type="primary", disabled=image is None, use_container_width=True)

with result_panel:
    st.header("Результат", anchor=False)
    if submitted:
        st.session_state.pop("result", None)
        try:
            with st.spinner("Оцениваем предмет…"):
                load_catalog(catalog)
                st.session_state.result = estimate(image)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile, RuntimeError) as exc:
            st.error("Не удалось оценить фото. Попробуйте ещё раз.")
            with st.expander("Подробности ошибки"):
                st.text(str(exc))
            st.stop()

    result = st.session_state.get("result")
    if result is None:
        if image is None:
            st.caption("Загрузите фото, чтобы узнать ориентировочную цену.")
        else:
            st.caption("Нажмите «Оценить фото», чтобы рассчитать цену.")
        st.stop()

    st.metric("Ориентировочная цена", format_price(result.price))
    if result.price_range:
        low, high = result.price_range
        st.caption(f"Типичный диапазон · {format_price(low)} – {format_price(high)}")
    elif result.price is None:
        st.caption("В каталоге недостаточно данных для оценки цены.")

    st.divider()
    category, style = st.columns(2)
    category.caption("Категория")
    category.text(result.item)
    if result.style:
        style.caption("Вероятный стиль")
        style.text(result.style)

with st.container(border=True, key="similar-panel"):
    st.header("Похожие лоты", anchor=False)
    if not result.similar_items:
        st.caption("Подходящие лоты в каталоге не найдены.")

    for index, item in enumerate(result.similar_items):
        if index:
            st.divider()
        details, action = st.columns([4, 1], gap="medium", vertical_alignment="center")
        details.text(item.title or f"Лот {item.item_id}")
        details.caption(format_price(item.price) if item.price is not None else "Цена не указана")
        if item.image_url and item.image_url.startswith(("https://", "http://")):
            action.link_button("Фото лота", item.image_url, use_container_width=True)
