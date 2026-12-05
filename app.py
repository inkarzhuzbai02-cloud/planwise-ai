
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
Проанализируй загруженный архитектурный план с учётом требований пользователя.

Верни ТОЛЬКО корректный JSON. Не добавляй Markdown и пояснения за пределами JSON.

ТИП ЗДАНИЯ:

- apartment — квартира в многоквартирном доме;
- individual_house — индивидуальный жилой дом;
- unknown — тип здания определить не удалось.

Определяй тип здания по плану и требованиям пользователя.
Не определяй тип здания только по этажности.
Не используй пример из структуры JSON как готовый ответ.

ФОРМАТ ОТВЕТА:

{
  "summary": "Вывод 2-3 предложения",
  "apartment": {
    "building_type": "unknown",
    "rooms_count": null,
    "class": null,
    "is_attic": false
  },
  "rooms": [
    {
      "name": "Кухня-гостиная",
      "room_type": "kitchen_living_room",
      "area_m2": null,
      "zone": "жилая",
      "window_area_m2": null,
      "window_count": null,
      "windows_detected": null,
      "is_attic": false
    }
  ],
  "connections": [],
  "problems": [
    {
      "severity": "средняя",
      "issue": "",
      "advice": ""
    }
  ],
  "recommendations": []
}

ДОПУСТИМЫЕ ЗНАЧЕНИЯ room_type:

- living_room
- kitchen_living_room
- bedroom
- study
- nursery
- kitchen
- other

ПРАВИЛА ОПРЕДЕЛЕНИЯ ПОМЕЩЕНИЙ:

1. Кухню и гостиную, объединённые в одно помещение,
определяй как kitchen_living_room.
2. Отдельную кухню определяй как kitchen.
3. Отдельную гостиную определяй как living_room.
4. Не определяй тип помещения только по его площади.
5. Сохраняй названия помещений на языке пользователя.
6. Не объединяй разные помещения в одну запись.
7. Не дублируй помещения.

ПРАВИЛА ОПРЕДЕЛЕНИЯ ОКОН:

1. window_count — количество обнаруженных окон.
2. window_area_m2 — суммарная площадь остекления
помещения в квадратных метрах.
3. windows_detected:
   - true, если окна обнаружены;
   - false, если достоверно установлено их отсутствие;
   - null, если определить не удалось.
4. Не путай окна с дверями, витражными перегородками
и другими проёмами.
5. Не подставляй количество окон вместо площади окон.
6. Не вычисляй площадь окон по количеству окон.
7. Не придумывай размеры окон.
8. Если размеры окон не указаны и их нельзя
достоверно определить по чертежу, укажи null.
9. Если окно обнаружено, но его площадь неизвестна,
укажи window_count и windows_detected,
а window_area_m2 оставь null.
10. Если достоверно установлено отсутствие окон,
укажи window_count: 0 и windows_detected: false.
11. Если изображение не позволяет определить наличие окон,
укажи null.

ОБЩИЕ ПРАВИЛА:

1. Не придумывай площади помещений.
2. Если площадь неизвестна, укажи null.
3. Количество комнат указывай только при достаточных данных.
4. Класс квартиры указывай только при наличии информации.
5. Если данные неизвестны, укажи null.
6. Не придумывай связи между помещениями.
7. Не выдавай предположения за установленные факты.
8. Не определяй соответствие нормативам без необходимых данных.
9. Учитывай требования пользователя.
10. Не добавляй помещения, которых нет на плане.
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
        doc = fitz.open(
            stream=data,
            filetype="pdf"
        )

        if len(doc) == 0:
            raise ValueError("PDF-файл пустой.")

        data = doc[0].get_pixmap(
            dpi=150
        ).tobytes("png")

    img = Image.open(
        io.BytesIO(data)
    ).convert("RGB")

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

    return Image.fromarray(
        gray
    ).convert("RGB")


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
            return float(
                match.group().replace(",", ".")
            )

    except (ValueError, TypeError):
        pass

    return None


def get_apartment_data(result, requirements):
    apartment = result.get("apartment") or {}

    building_type = str(
        apartment.get("building_type") or "unknown"
    ).lower().strip()

    if building_type not in [
        "apartment",
        "flat",
        "individual_house",
        "private_house",
        "house"
    ]:
        building_type = "unknown"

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

    if apartment_class:
        apartment_class = str(
            apartment_class
        ).upper().strip()

    if apartment_class not in ["III", "IV"]:
        apartment_class = None

    if not apartment_class:
        match = re.search(
            r"\b(III|IV)\b",
            requirements.upper()
        )

        if match:
            apartment_class = match.group(1)

    return (
        building_type,
        rooms_count,
        apartment_class
    )


def run_norm_check(result, requirements):

    (
        building_type,
        rooms_count,
        apartment_class
    ) = get_apartment_data(
        result,
        requirements
    )

    # Если это индивидуальный жилой дом,
    # не запускаем квартирные проверки.
    if str(building_type).lower().strip() in [
        "individual_house",
        "private_house",
        "house",
        "индивидуальный жилой дом",
        "частный дом"
    ]:
        layout = ApartmentLayout(
            rooms=[],
            rooms_count=rooms_count,
            building_type="individual_house",
            apartment_class=apartment_class
        )

        checker = NormChecker()
        return checker.check(layout)

    rooms = []

    for item in result.get("rooms", []):

        area = parse_area(
            item.get("area_m2")
        )

        if area is None or area <= 0:
            continue

        window_area = parse_area(
            item.get("window_area_m2")
        )

        window_count = parse_area(
            item.get("window_count")
        )

        raw_detected = item.get(
            "windows_detected"
        )

        if isinstance(raw_detected, bool):
            windows_detected = raw_detected

        elif window_count is not None:
            windows_detected = window_count > 0

        else:
            windows_detected = False

        room = Room(
            name=str(
                item.get("name", "Помещение")
            ),
            room_type=str(
                item.get("room_type", "other")
            ).lower().strip(),
            area_m2=area,
            window_area_m2=window_area,
            windows_detected=windows_detected,
            is_attic=(
                item.get("is_attic") is True
            )
        )

        rooms.append(room)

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

    md += result.get(
        "summary", ""
    )

    md += "\n\n## Помещения\n"

    for room in result.get("rooms", []):

        md += (
            f"- {room.get('name')} "
            f"({room.get('area_m2')} м²), "
            f"тип: {room.get('room_type')}, "
            f"зона: {room.get('zone')}, "
            f"окон: {room.get('window_count')}, "
            f"площадь окон: {room.get('window_area_m2')} м²\n"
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

    for recommendation in result.get(
        "recommendations", []
    ):
        md += f"- {recommendation}\n"

    if norm_result:

        md += "\n## Предварительная нормативная проверка\n"

        md += (
            f"Общий статус: "
            f"{norm_result['overall_status']}\n\n"
        )

        md += (
            norm_result["verification_notice"]
            + "\n\n"
        )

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

st.caption(
    "Анализ архитектурных планов с помощью ИИ"
)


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


if st.button(
    "Анализировать",
    type="primary"
):

    key = get_key()

    if not key:
        st.error(
            "Не найден GEMINI_API_KEY"
        )
        st.stop()

    if not file:
        st.warning(
            "Сначала загрузите план"
        )
        st.stop()

    try:
        img = load_image(file)

    except Exception as error:
        st.error(
            f"Ошибка загрузки файла: {error}"
        )
        st.stop()

    st.image(
        img,
        caption="Загруженный план"
    )

    with st.spinner(
        "ИИ анализирует план..."
    ):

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
                + "\nТребования пользователя: "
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

            result = json.loads(
                response.text
            )

        except Exception as error:
            st.error(
                f"Ошибка анализа: {error}"
            )
            st.stop()

    st.subheader("Вывод")

    st.write(
        result.get("summary", "")
    )

    st.subheader("Помещения")

    rooms_display = []

    for room in result.get("rooms", []):

        rooms_display.append({
            "Название": room.get("name"),
            "Тип": room.get("room_type"),
            "Площадь, м²": room.get("area_m2"),
            "Зона": room.get("zone"),
            "Количество окон": room.get("window_count"),
            "Площадь окон, м²": room.get("window_area_m2"),
            "Окна обнаружены": room.get("windows_detected")
        })

    st.table(rooms_display)

    st.subheader("Связи")

    for connection in result.get(
        "connections", []
    ):
        st.write("•", connection)

    st.subheader("Возможные проблемы")

    for problem in result.get("problems", []):

        st.warning(
            f"**{problem.get('severity')}**: "
            f"{problem.get('issue')}\n\n"
            f"Совет: {problem.get('advice')}"
        )

    st.subheader("Рекомендации")

    for recommendation in result.get(
        "recommendations", []
    ):
        st.success(recommendation)

    st.divider()

    st.subheader("Нормативная проверка")

    norm_result = None

    try:
        norm_result = run_norm_check(
            result,
            req
        )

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
                st.success(
                    finding["message"]
                )

            elif status == "fail":
                st.error(
                    finding["message"]
                )

            else:
                st.warning(
                    f"{status}: {finding['message']}"
                )

    except Exception as error:

        st.error(
            f"Ошибка нормативной проверки: {error}"
        )

    st.download_button(
        "Скачать отчёт",
        to_md(result, norm_result),
        file_name="planwise_report.md",
        mime="text/markdown"
    )

    st.caption(
        "Результаты являются предварительными "
        "и требуют проверки специалистом."
    )
