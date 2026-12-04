import io
import os
import json
import re

import fitz
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from google import genai
from google.genai import types

from norm_checker import NormChecker, Room, ApartmentLayout


MODEL = "gemini-3.6-flash"

PROMPT = """
Ты опытный архитектор-консультант.
Проанализируй план здания с учётом требований пользователя.

Ответь ТОЛЬКО JSON в следующем формате:
Тип здания определяй по плану и требованиям пользователя:
- apartment — квартира в многоквартирном доме;
- individual_house — индивидуальный жилой дом;
- unknown — тип здания определить не удалось.

Не определяй тип здания по этажности.
{
 "summary": "Вывод 2-3 предложения",
 "apartment": {
   "building_type": "individual_house",
   "rooms_count": null,
   "class": null,
   "is_attic": false
},
 "rooms": [
   {
     "name": "Гостиная",
     "room_type": "living_room",
     "area_m2": 18,
     "zone": "жилая",
     "window_area_m2": null,
     "windows_detected": null,
     "is_attic": false
   }
 ],
 "connections": ["Кухня - Гостиная: прямая связь"],
 "problems": [
   {
     "severity": "высокая",
     "issue": "",
     "advice": ""
   }
 ],
 "recommendations": [""]
}

Допустимые значения room_type:
living_room, bedroom, study, nursery, kitchen, other.

Правила:
1. Не придумывай площади помещений.
2. Если площадь неизвестна, укажи null.
3. Если окно не читается, укажи null.
4. Не определяй площадь окна по предположению.
5. Количество комнат и класс квартиры указывай только
   при наличии достаточных данных.
6. Если данные неизвестны, укажи null.
7. Не путай окна и дверные проёмы.
8. Сохраняй названия помещений на языке пользователя.
"""


def get_key():
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key

    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


def load_image(file):
    data = file.read()

    if file.type == "application/pdf":
        doc = fitz.open(stream=data, filetype="pdf")
        data = doc[0].get_pixmap(dpi=150).tobytes("png")

    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((1600, 1600))

    return img


def enhance(img):
    gray = cv2.cvtColor(
        np.array(img),
        cv2.COLOR_RGB2GRAY
    )

    gray = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(gray)

    return Image.fromarray(gray).convert("RGB")


def parse_area(value):
    if value is None:
        return None

    try:
        if isinstance(value, (int, float)):
            return float(value)

        match = re.search(
            r"\d+(?:[.,]\d+)?",
            str(value)
        )

        if match:
            return float(match.group().replace(",", "."))

    except (ValueError, TypeError):
        pass

    return None

def get_apartment_data(result, requirements):
    apartment = result.get("apartment") or {}

    building_type = apartment.get(
        "building_type",
        "unknown"
    )

    rooms_count = apartment.get("rooms_count")

    if rooms_count is None:
        match = re.search(
            r"([1-4])\s*(?:-|\s)?комнат",
            requirements.lower()
        )

        if match:
            rooms_count = int(match.group(1))

    try:
        rooms_count = int(rooms_count)
    except (ValueError, TypeError):
        rooms_count = 0

    apartment_class = apartment.get("class")

    return building_type, rooms_count, apartment_class

    rooms_count = apartment.get("rooms_count")

    if rooms_count is None:
        match = re.search(
            r"([1-4])\s*(?:-|\s)?комнат",
            requirements.lower()
        )

        if not match:
            match = re.search(
                r"([1-4])\s*[- ]?бөлмелі",
                requirements.lower()
            )

        if match:
            rooms_count = int(match.group(1))

    if rooms_count is None:
        room_types = [
            room.get("room_type")
            for room in result.get("rooms", [])
        ]

        rooms_count = sum(
            1 for room_type in room_types
            if room_type in [
                "living_room",
                "bedroom",
                "nursery"
            ]
        )

    try:
        rooms_count = int(rooms_count)
    except (ValueError, TypeError):
        rooms_count = 0

    apartment_class = apartment.get("class")

    if not apartment_class:
        match = re.search(
            r"\b(III|IV)\b",
            requirements.upper()
        )

        if match:
            apartment_class = match.group(1)

    return rooms_count, apartment_class


def run_norm_check(result, requirements):
    rooms = []

    for item in result.get("rooms", []):
        area = parse_area(item.get("area_m2"))

        if area is None or area <= 0:
            continue

        room = Room(
            name=str(item.get("name", "Помещение")),
            room_type=str(item.get("room_type", "other")),
            area_m2=area,
            window_area_m2=parse_area(
                item.get("window_area_m2")
            ),
            windows_detected=(
                item.get("windows_detected") is True
            ),
            is_attic=(
                item.get("is_attic") is True
            )
        )

        rooms.append(room)

  def run_norm_check(result, requirements):
    building_type, rooms_count, apartment_class = get_apartment_data(
        result,
        requirements
    )

    layout = ApartmentLayout(
        rooms=rooms,
        rooms_count=rooms_count,
        building_type=building_type,
        apartment_class=apartment_class
    )

    checker = NormChecker()
    return checker.check(layout)


def to_md(result, norm_result=None):
    md = "# Отчёт PLANWISE AI\n\n"
    md += result.get("summary", "")
    md += "\n\n## Помещения\n"

    for room in result.get("rooms", []):
        md += (
            f"- {room.get('name')} "
            f"({room.get('area_m2')} м²), "
            f"{room.get('zone')}\n"
        )

    md += "\n## Связи\n"

    for connection in result.get("connections", []):
        md += f"- {connection}\n"

    md += "\n## Проблемы\n"

    for problem in result.get("problems", []):
        md += (
            f"- [{problem.get('severity')}] "
            f"{problem.get('issue')}. "
            f"Совет: {problem.get('advice')}\n"
        )

    md += "\n## Рекомендации\n"

    for recommendation in result.get("recommendations", []):
        md += f"- {recommendation}\n"

    if norm_result:
        md += "\n## Предварительная нормативная проверка\n"
        md += (
            f"Общий статус: "
            f"{norm_result['overall_status']}\n\n"
        )

        md += norm_result["verification_notice"] + "\n\n"

        for finding in norm_result["findings"]:
            md += (
                f"- {finding['name']}: "
                f"{finding['status']}. "
                f"{finding['message']}\n"
            )

    return md


st.set_page_config(
    page_title="PLANWISE AI",
    page_icon="🏠"
)

st.title("🏠 PLANWISE AI")
st.caption("Анализ архитектурных планов с помощью ИИ")

lang = st.selectbox(
    "Язык отчёта",
    ["Русский", "Қазақша"]
)

file = st.file_uploader(
    "Загрузите план",
    type=["jpg", "jpeg", "png", "pdf"]
)

req = st.text_area(
    "Требования",
    placeholder=(
        "Например: 3-комнатная квартира, "
        "кухня-гостиная, санузел с окном"
    )
)

use_cv = st.checkbox(
    "Улучшить контраст (OpenCV)",
    value=True
)


if st.button("Анализировать", type="primary"):

    key = get_key()

    if not key:
        st.error("Не найден GEMINI_API_KEY")
        st.stop()

    if not file:
        st.warning("Сначала загрузите план")
        st.stop()

    img = load_image(file)

    st.image(
        img,
        caption="Загруженный план"
    )

    with st.spinner("ИИ анализирует план..."):

        try:
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(
                        attempts=5
                    )
                )
            )

            text = (
                PROMPT
                + "\nЯзык ответа: "
                + lang
                + "\nТребования: "
                + (req or "не указаны")
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    enhance(img) if use_cv else img,
                    text
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )

            result = json.loads(response.text)

        except Exception as error:
            st.error(f"Ошибка анализа: {error}")
            st.stop()

    st.subheader("Вывод")
    st.write(result.get("summary", ""))

    st.subheader("Помещения")
    st.table(result.get("rooms", []))

    st.subheader("Связи")

    for connection in result.get("connections", []):
        st.write("•", connection)

    st.subheader("Возможные проблемы")

    for problem in result.get("problems", []):
        st.warning(
            f"**{problem.get('severity')}**: "
            f"{problem.get('issue')}\n\n"
            f"Совет: {problem.get('advice')}"
        )

    st.subheader("Рекомендации")

    for recommendation in result.get("recommendations", []):
        st.success(recommendation)

    st.divider()
    st.subheader("Нормативная проверка")

    try:
        norm_result = run_norm_check(result, req)

        st.info(
            norm_result["verification_notice"]
        )

        st.write(
            "Общий статус:",
            norm_result["overall_status"]
        )

        for finding in norm_result["findings"]:

            st.markdown(
                f"**{finding['name']}** "
                f"(пункт {finding['paragraph']})"
            )

            status = finding["status"]

            if status == "pass":
                st.success(finding["message"])

            elif status == "fail":
                st.error(finding["message"])

            else:
                st.warning(
                    f"{status}: {finding['message']}"
                )

    except Exception as error:
        st.error(
            f"Ошибка нормативной проверки: {error}"
        )
        norm_result = None

    st.download_button(
        "Скачать отчёт",
        to_md(result, norm_result),
        file_name="planwise_report.md"
    )

    st.caption(
        "Результаты являются предварительными "
        "и требуют проверки специалистом."
    )
