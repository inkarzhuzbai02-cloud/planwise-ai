
import io
import os
import json
import re
import html

import fitz
import cv2
import numpy as np
import streamlit as st

from PIL import Image
from google import genai
from google.genai import types

from norm_checker import NormChecker, Room, ApartmentLayout


# =====================================================
# 1. НАСТРОЙКИ
# =====================================================

st.set_page_config(
    page_title="PLANWISE AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL = "gemini-3.6-flash"


# =====================================================
# 2. PROMPT ДЛЯ GEMINI
# =====================================================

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


# =====================================================
# 3. ПОЛУЧЕНИЕ API-КЛЮЧА
# =====================================================

def get_key():

    key = os.environ.get("GEMINI_API_KEY")

    if key:
        return key

    try:
        return st.secrets["GEMINI_API_KEY"]

    except Exception:
        return None


# =====================================================
# 4. ЗАГРУЗКА И ОБРАБОТКА ИЗОБРАЖЕНИЯ
# =====================================================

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


# =====================================================
# 5. ОБРАБОТКА ПЛОЩАДЕЙ
# =====================================================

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


# =====================================================
# 6. ОПРЕДЕЛЕНИЕ ТИПА ЗДАНИЯ
# =====================================================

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


# =====================================================
# 7. НОРМАТИВНАЯ ПРОВЕРКА
# =====================================================

def run_norm_check(result, requirements):

    (
        building_type,
        rooms_count,
        apartment_class
    ) = get_apartment_data(
        result,
        requirements
    )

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

        raw_count = item.get("window_count")

        window_count = parse_area(raw_count)

        raw_detected = item.get(
            "windows_detected"
        )

        if isinstance(raw_detected, bool):

            windows_detected = raw_detected

        elif window_count is not None:

            windows_detected = window_count > 0

        else:

            windows_detected = None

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


# =====================================================
# 8. СОЗДАНИЕ ОТЧЁТА
# =====================================================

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


# =====================================================
# 9. ИСТОРИЯ ЗАПРОСОВ
# =====================================================

if "recent_requests" not in st.session_state:

    st.session_state.recent_requests = []


if "requirements_input" not in st.session_state:

    st.session_state.requirements_input = ""


def set_requirement(value):

    st.session_state.requirements_input = value


def remember_request(value):

    value = value.strip()

    if not value:
        return

    history = st.session_state.recent_requests

    if value in history:
        history.remove(value)

    history.insert(0, value)

    st.session_state.recent_requests = history[:5]


# =====================================================
# 10. ДИЗАЙН
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            circle at 10% 0%,
            #342126 0%,
            transparent 35%
        ),
        linear-gradient(
            145deg,
            #151515,
            #1c191a
        );
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #f5f1f1 !important;
}

p, label, .stMarkdown {
    color: #dedada;
}

.hero {
    padding: 30px;
    border-radius: 24px;
    background: linear-gradient(
        135deg,
        #382328,
        #211c1e
    );
    border: 1px solid #67404a;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 1px;
}

.hero-subtitle {
    color: #c9b9bd;
    font-size: 17px;
    margin-top: 8px;
}

.section-card {
    background: #252122;
    border: 1px solid #40383a;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #252122;
    border: 1px dashed #9b5965;
    border-radius: 16px;
    padding: 12px;
}

div[data-testid="stTextArea"] textarea {
    background: #252122;
    border: 1px solid #514448;
    border-radius: 14px;
    color: white;
}

div[data-testid="stSelectbox"] > div > div {
    background: #252122;
    border-radius: 12px;
}

.stButton > button {
    border-radius: 12px;
    border: 1px solid #65434b;
    background: #302629;
    color: #f5eeee;
    min-height: 42px;
    transition: 0.2s;
}

.stButton > button:hover {
    border-color: #d66a79;
    background: #493037;
    color: white;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(
        135deg,
        #c34e5c,
        #963844
    );
    border: none;
    color: white;
    font-weight: 700;
    min-height: 55px;
    font-size: 17px;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(
        135deg,
        #d15b6a,
        #a9404d
    );
}

div[data-testid="stMetric"] {
    background: #292324;
    border: 1px solid #493b3f;
    border-radius: 16px;
    padding: 17px;
}

div[data-testid="stExpander"] {
    border: 1px solid #493b3f;
    border-radius: 14px;
    background: #211e1f;
}

div[data-testid="stDownloadButton"] button {
    border-radius: 12px;
    background: #343034;
    border: 1px solid #8b5963;
    color: white;
}

hr {
    border-color: #493b3f;
}

.small-caption {
    color: #a99da0;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 11. ШАПКА САЙТА
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">🏠 PLANWISE AI</div>
    <div class="hero-subtitle">
        Интеллектуальный анализ архитектурных планов
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 12. ЯЗЫК ОТЧЁТА
# =====================================================

st.subheader("Настройки анализа")

lang = st.selectbox(
    "Язык отчёта",
    ["Русский", "Қазақша"]
)


# =====================================================
# 13. ПОСЛЕДНИЕ ЗАПРОСЫ
# =====================================================

st.subheader("🕘 Последние запросы")

recent = st.session_state.recent_requests

if recent:

    st.caption(
        "Нажми на запрос, чтобы использовать его повторно."
    )

    for i in range(0, len(recent), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            index = i + j

            if index < len(recent):

                query = recent[index]

                with col:

                    label = query

                    if len(label) > 55:
                        label = label[:52] + "..."

                    st.button(
                        f"↻ {label}",
                        key=f"recent_{index}",
                        on_click=set_requirement,
                        args=(query,),
                        use_container_width=True
                    )

else:

    st.markdown("""
    <div class="section-card">
        <span class="small-caption">
            Здесь появятся твои последние 5 запросов.
        </span>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 14. БЫСТРЫЕ ШАБЛОНЫ
# =====================================================

st.subheader("⚡ Быстрые шаблоны")

templates = [
    (
        "🏢 2 комнаты",
        "Квартира, 2 комнаты, отдельная кухня, гостиная и спальня"
    ),
    (
        "🏢 3 комнаты",
        "Квартира, 3 комнаты, отдельная кухня, гостиная и две спальни"
    ),
    (
        "🏡 Частный дом",
        "Частный дом, гостиная, кухня, спальни и санузел"
    )
]

template_cols = st.columns(3)

for i, col in enumerate(template_cols):

    with col:

        st.button(
            templates[i][0],
            key=f"template_{i}",
            on_click=set_requirement,
            args=(templates[i][1],),
            use_container_width=True
        )


# =====================================================
# 15. ЗАГРУЗКА ПЛАНА
# =====================================================

st.divider()

st.subheader("📐 Загрузка архитектурного плана")

file = st.file_uploader(
    "Выбери изображение или PDF-файл",
    type=["jpg", "jpeg", "png", "pdf"],
    help="Поддерживаются JPG, PNG и PDF."
)

st.caption(
    "Поддерживаемые форматы: JPG, PNG, PDF."
)


# =====================================================
# 16. ТРЕБОВАНИЯ
# =====================================================

st.subheader("📝 Требования к планировке")

req = st.text_area(
    "Опиши тип здания и необходимые помещения",
    placeholder=(
        "Например: квартира, 3 комнаты, "
        "отдельная кухня, гостиная и спальня"
    ),
    height=120,
    key="requirements_input"
)


# =====================================================
# 17. ДОПОЛНИТЕЛЬНЫЕ НАСТРОЙКИ
# =====================================================

with st.expander("⚙️ Дополнительные настройки"):

    use_cv = st.checkbox(
        "Улучшить контраст изображения (OpenCV)",
        value=True
    )

    st.caption(
        "OpenCV повышает контраст изображения "
        "перед передачей плана на анализ."
    )


# =====================================================
# 18. КНОПКА АНАЛИЗА
# =====================================================

st.markdown("---")

analyze = st.button(
    "✦  Анализировать план",
    type="primary",
    use_container_width=True
)


# =====================================================
# 19. ЗАПУСК АНАЛИЗА
# =====================================================

if analyze:

    key = get_key()

    if not key:

        st.error(
            "Не найден GEMINI_API_KEY."
        )

        st.stop()

    if not file:

        st.warning(
            "Сначала загрузи архитектурный план."
        )

        st.stop()

    try:

        img = load_image(file)

    except Exception as error:

        st.error(
            f"Ошибка загрузки файла: {error}"
        )

        st.stop()

    with st.expander(
        "Предпросмотр загруженного плана",
        expanded=True
    ):

        st.image(
            img,
            caption="Загруженный архитектурный план",
            use_container_width=True
        )

    with st.spinner(
        "✦ PLANWISE AI анализирует план..."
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

            remember_request(req)

        except Exception as error:

            st.error(
                f"Ошибка анализа: {error}"
            )

            st.stop()


    # =================================================
    # 20. РЕЗУЛЬТАТЫ АНАЛИЗА
    # =================================================

    st.divider()

    st.markdown("## 📊 Результаты анализа")

    st.markdown("### Общий вывод")

    st.info(
        result.get("summary", "Вывод отсутствует.")
    )


    # =================================================
    # 21. ОБЩАЯ ИНФОРМАЦИЯ
    # =================================================

    rooms = result.get("rooms", [])

    metric_cols = st.columns(2)

    with metric_cols[0]:

        st.metric(
            "Обнаружено помещений",
            len(rooms)
        )

    with metric_cols[1]:

        known_areas = [
            parse_area(room.get("area_m2"))
            for room in rooms
        ]

        total_area = sum(
            area
            for area in known_areas
            if area is not None
        )

        st.metric(
            "Суммарная известная площадь",
            f"{total_area:.1f} м²"
        )


    # =================================================
    # 22. ПОМЕЩЕНИЯ
    # =================================================

    st.subheader("🏠 Помещения")

    rooms_display = []

    for room in rooms:

        rooms_display.append({

            "Название": room.get("name"),

            "Тип": room.get("room_type"),

            "Площадь, м²": room.get("area_m2"),

            "Зона": room.get("zone"),

            "Количество окон": room.get("window_count"),

            "Площадь окон, м²": room.get("window_area_m2"),

            "Окна обнаружены": room.get("windows_detected")

        })

    if rooms_display:

        st.dataframe(
            rooms_display,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Помещения не обнаружены."
        )


    # =================================================
    # 23. СВЯЗИ МЕЖДУ ПОМЕЩЕНИЯМИ
    # =================================================

    connections = result.get(
        "connections", []
    )

    with st.expander(
        f"🔗 Связи между помещениями ({len(connections)})"
    ):

        if connections:

            for connection in connections:

                if isinstance(connection, dict):

                    source = connection.get("from", "")
                    target = connection.get("to", "")

                    st.write(
                        f"• {source} → {target}"
                    )

                else:

                    st.write(
                        "•",
                        connection
                    )

        else:

            st.info(
                "Связи не указаны."
            )


    # =================================================
    # 24. ПРОБЛЕМЫ
    # =================================================

    st.subheader("⚠️ Возможные проблемы")

    problems = result.get(
        "problems", []
    )

    if problems:

        for problem in problems:

            severity = problem.get(
                "severity",
                "Не указана"
            )

            with st.container(border=True):

                st.markdown(
                    f"**Уровень: {severity}**"
                )

                st.write(
                    problem.get("issue", "")
                )

                st.info(
                    "Рекомендация: "
                    + str(
                        problem.get("advice", "")
                    )
                )

    else:

        st.success(
            "ИИ не указал проблем в планировке."
        )


    # =================================================
    # 25. РЕКОМЕНДАЦИИ
    # =================================================

    st.subheader("💡 Рекомендации")

    recommendations = result.get(
        "recommendations", []
    )

    if recommendations:

        for i, recommendation in enumerate(
            recommendations,
            1
        ):

            with st.container(border=True):

                st.markdown(
                    f"**{i}.** {recommendation}"
                )

    else:

        st.info(
            "Рекомендации отсутствуют."
        )


    # =================================================
    # 26. НОРМАТИВНАЯ ПРОВЕРКА
    # =================================================

    st.divider()

    st.subheader("📋 Нормативная проверка")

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

        if building_type == "individual_house":

            st.info(
                "Для индивидуальных жилых домов "
                "нормативы пока не загружены."
            )

        elif building_type == "unknown":

            st.info(
                "Не удалось определить тип здания. "
                "Нормативная проверка не выполнена."
            )

        else:

            st.info(
                norm_result.get(
                    "verification_notice",
                    ""
                )
            )

            st.markdown(
                f"""
                <div class="section-card">
                    <b>Общий статус проверки:</b>
                    {html.escape(str(norm_result.get("overall_status", "не указан")))}
                </div>
                """,
                unsafe_allow_html=True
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


    # =================================================
    # 27. СКАЧИВАНИЕ ОТЧЁТА
    # =================================================

    st.divider()

    st.subheader("📥 Скачать результаты")

    st.download_button(
        "⬇️ Скачать отчёт",
        to_md(result, norm_result),
        file_name="planwise_report.md",
        mime="text/markdown",
        use_container_width=True
    )

    st.caption(
        "Результаты анализа предварительные. "
        "Нормативные выводы требуют проверки специалистом."
    )


# =====================================================
# 28. ПОДВАЛ
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#a99da0;
        padding:12px;
        font-size:13px;
    ">
        PLANWISE AI · ARCHMIND
        <br>
        Интеллектуальный анализ архитектурных планов
    </div>
    """,
    unsafe_allow_html=True
)
