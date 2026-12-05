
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

Верни ТОЛЬКО корректный JSON.
Не добавляй Markdown и пояснения за пределами JSON.

ТИП ЗДАНИЯ:

- apartment — квартира в многоквартирном доме;
- individual_house — индивидуальный жилой дом;
- unknown — тип здания определить не удалось.

Если пользователь прямо указывает, что это квартира,
определи building_type как apartment.

Если пользователь указывает частный дом,
индивидуальный жилой дом или коттедж,
определи building_type как individual_house.

Не определяй тип здания только по этажности.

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
4. Не определяй тип помещения только по площади.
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
8. Если размеры окон неизвестны, укажи null.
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


def normalize_building_type(value):

    value = str(
        value or ""
    ).lower().strip()

    if value in [
        "apartment",
        "flat",
        "квартира",
        "многоквартирный дом",
        "многоквартирная квартира"
    ]:
        return "apartment"

    if value in [
        "individual_house",
        "private_house",
        "house",
        "индивидуальный жилой дом",
        "индивидуальный жилой",
        "индивидуальный дом",
        "частный дом",
        "жилой дом",
        "коттедж",
        "частный жилой дом"
    ]:
        return "individual_house"

    return "unknown"


def get_apartment_data(result, requirements):

    apartment = result.get("apartment") or {}

    user_text = str(
        requirements or ""
    ).lower()

    # Приоритет у прямого указания пользователя.
    if re.search(
        r"квартир\w*|многоквартирн\w*|апартамент\w*",
        user_text
    ):
        building_type = "apartment"

    elif re.search(
        r"индивидуальн\w+\s+жил\w+\s+дом|"
        r"частн\w+\s+дом|"
        r"коттедж\w*",
        user_text
    ):
        building_type = "individual_house"

    else:
        building_type = normalize_building_type(
            apartment.get("building_type")
        )

    # Если пользователь не указал тип,
    # дополнительно проверяем описание Gemini.
    if building_type == "unknown":

        summary = str(
            result.get("summary", "")
        ).lower()

        if re.search(
            r"квартир\w*|многоквартирн\w*",
            summary
        ):
            building_type = "apartment"

        elif re.search(
            r"индивидуальн\w+\s+жил\w+\s+дом|"
            r"частн\w+\s+дом|"
            r"коттедж\w*",
            summary
        ):
            building_type = "individual_house"

    rooms_count = apartment.get("rooms_count")

    if rooms_count is None:
        match = re.search(
            r"([1-4])\s*(?:-|\s)?комнат",
            user_text
        )

        if match:
            rooms_count = int(
                match.group(1)
            )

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
            user_text.upper()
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

    # Индивидуальный жилой дом.
    if building_type == "individual_house":

        return {
            "building_type": "individual_house",
            "overall_status": "not_checked",
            "verification_notice": (
                "Для индивидуальных жилых домов у нас "
                "ещё не загружены нормативы."
            ),
            "findings": []
        }

    # Неизвестный тип здания.
    if building_type == "unknown":

        return {
            "building_type": "unknown",
            "overall_status": "not_checked",
            "verification_notice": (
                "Не удалось определить тип здания. "
                "Нормативная проверка не выполнена."
            ),
            "findings": []
        }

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
        building_type="apartment",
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

        if isinstance(connection, dict):

            source = connection.get("from", "")
            target = connection.get("to", "")

            md += f"- {source} → {target}\n"

        else:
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

        building_type = norm_result.get(
            "building_type",
            "unknown"
        )

        md += "\n## Нормативная проверка\n\n"

        if building_type == "individual_house":

            md += (
                "Для индивидуальных жилых домов у нас "
                "ещё не загружены нормативы.\n"
            )

        elif building_type == "unknown":

            md += (
                "Не удалось определить тип здания. "
                "Нормативная проверка не выполнена.\n"
            )

        else:

            md += (
                f"Общий статус: "
                f"{norm_result.get('overall_status')}\n\n"
            )

            md += (
                norm_result.get(
                    "verification_notice", ""
                )
                + "\n\n"
            )

            for finding in norm_result.get(
                "findings", []
            ):

                md += (
                    f"- {finding.get('name')}: "
                    f"{finding.get('status')}. "
                    f"{finding.get('message')}\n"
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
        "Например: квартира, 3 комнаты, "
        "отдельная кухня, гостиная и спальня"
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

        if isinstance(connection, dict):

            source = connection.get("from", "")
            target = connection.get("to", "")

            st.write(
                f"• {source} → {target}"
            )

        else:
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

    norm_result = None

    try:

        norm_result = run_norm_check(
            result,
            req
        )

        building_type = norm_result.get(
            "building_type",
            "unknown"
        )

        st.subheader("Нормативная проверка")

        if building_type == "individual_house":

            st.info(
                "Для индивидуальных жилых домов у нас "
                "ещё не загружены нормативы."
            )

        elif building_type == "unknown":

            st.info(
                "Не удалось определить тип здания. "
                "Нормативная проверка не выполнена."
            )

        else:

            st.info(
                norm_result.get(
                    "verification_notice", ""
                )
            )

            st.write(
                "Общий статус:",
                norm_result.get("overall_status")
            )

            for finding in norm_result.get(
                "findings", []
            ):

                st.markdown(
                    f"**{finding.get('name')}** "
                    f"(пункт {finding.get('paragraph')})"
                )

                status = finding.get("status")

                if status == "pass":

                    st.success(
                        finding.get("message")
                    )

                elif status == "fail":

                    st.error(
                        finding.get("message")
                    )

                else:

                    st.warning(
                        f"{status}: "
                        f"{finding.get('message')}"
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
