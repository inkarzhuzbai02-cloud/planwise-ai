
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
Проанализируй загруженный архитектурный план
с учётом требований пользователя.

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
# 3. CSS ДИЗАЙН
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
    max-width: 1150px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #f5f1f1 !important;
}

p, label {
    color: #dedada;
}

.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(
        135deg,
        #382328,
        #211c1e
    );
    border: 1px solid #67404a;
    margin-bottom: 20px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
}

.hero-subtitle {
    color: #c9b9bd;
    font-size: 16px;
    margin-top: 7px;
}

.section-card {
    background: #252122;
    border: 1px solid #493b3f;
    border-radius: 17px;
    padding: 20px;
    margin-bottom: 14px;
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
    min-height: 52px;
}

div[data-testid="stTextArea"] textarea {
    background: #252122;
    border: 1px solid #514448;
    border-radius: 12px;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #252122;
    border: 1px dashed #9b5965;
    border-radius: 15px;
    padding: 12px;
}

div[data-testid="stMetric"] {
    background: #292324;
    border: 1px solid #493b3f;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stExpander"] {
    border: 1px solid #493b3f;
    border-radius: 13px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #493b3f;
    border-radius: 12px;
}

.nav-label {
    color: #bcaeb2;
    font-size: 12px;
    margin-bottom: 5px;
}

.footer {
    text-align: center;
    color: #a99da0;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =====================================================

def get_key():

    key = os.environ.get("GEMINI_API_KEY")

    if key:
        return key

    try:
        return st.secrets["GEMINI_API_KEY"]

    except Exception:
        return None


def load_image(file):

    data = file.getvalue()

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

        doc.close()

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


# =====================================================
# 5. ОПРЕДЕЛЕНИЕ ТИПА ЗДАНИЯ
# =====================================================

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
# 6. НОРМАТИВНАЯ ПРОВЕРКА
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
                "Для индивидуальных жилых домов "
                "нормативы пока не загружены."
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


# =====================================================
# 7. ФОРМИРОВАНИЕ ОТЧЁТА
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
                "Для индивидуальных жилых домов "
                "нормативы пока не загружены.\n"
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
# 8. СОСТОЯНИЕ ПРИЛОЖЕНИЯ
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
# 9. ШАПКА САЙТА
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">🏠 PLANWISE AI</div>

    <div class="hero-subtitle">
        Интеллектуальная платформа для анализа
        архитектурных планов
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 10. ВЕРХНЕЕ МЕНЮ
# =====================================================

pages = [
    "🏠 Главная",
    "📚 Нормативы РК",
    "📐 Калькулятор",
    "📖 Справочник",
    "⚙️ Как работает",
    "ℹ️ О проекте"
]

page_names = [
    "Главная",
    "Нормативы РК",
    "Калькулятор",
    "Справочник",
    "Как работает",
    "О проекте"
]

selected = st.radio(
    "Навигация",
    pages,
    horizontal=True,
    label_visibility="collapsed",
    key="navigation"
)

page = page_names[pages.index(selected)]

st.divider()


# =====================================================
# 11. ГЛАВНАЯ
# =====================================================

if page == "Главная":

    st.title("Анализ архитектурного плана")

    st.caption(
        "Загрузи план, укажи требования и получи аналитический отчёт."
    )

    lang = st.selectbox(
        "Язык отчёта",
        ["Русский", "Қазақша"]
    )

    # История

    st.subheader("🕘 Последние запросы")

    recent = st.session_state.recent_requests

    if recent:

        for i in range(0, len(recent), 2):

            cols = st.columns(2)

            for j, col in enumerate(cols):

                index = i + j

                if index < len(recent):

                    query = recent[index]

                    label = query[:55]

                    if len(query) > 55:
                        label += "..."

                    with col:

                        st.button(
                            f"↻ {label}",
                            key=f"recent_{index}",
                            on_click=set_requirement,
                            args=(query,),
                            use_container_width=True
                        )

    else:

        st.caption(
            "Здесь появятся последние 5 запросов."
        )

    # Шаблоны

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

    cols = st.columns(3)

    for i, col in enumerate(cols):

        with col:

            st.button(
                templates[i][0],
                key=f"template_{i}",
                on_click=set_requirement,
                args=(templates[i][1],),
                use_container_width=True
            )

    st.divider()

    # Форма

    st.subheader("📐 Загрузка плана")

    file = st.file_uploader(
        "Выбери архитектурный план",
        type=["jpg", "jpeg", "png", "pdf"],
        key="plan_upload"
    )

    st.subheader("📝 Требования")

    req = st.text_area(
        "Опиши тип здания и необходимые помещения",
        placeholder=(
            "Например: квартира, 3 комнаты, "
            "отдельная кухня, гостиная и спальня"
        ),
        height=120,
        key="requirements_input"
    )

    with st.expander("⚙️ Дополнительные настройки"):

        use_cv = st.checkbox(
            "Улучшить контраст изображения (OpenCV)",
            value=True
        )

    # Кнопки

    col1, col2 = st.columns([3, 1])

    with col1:

        analyze = st.button(
            "✦ Анализировать план",
            type="primary",
            use_container_width=True
        )

    with col2:

        if st.button(
            "Очистить",
            use_container_width=True
        ):

            st.session_state.requirements_input = ""
            st.session_state.recent_requests = []

            st.rerun()

    if analyze:

        key = get_key()

        if not key:

            st.error(
                "Не найден GEMINI_API_KEY."
            )

            st.stop()

        if not file:

            st.warning(
                "Сначала загрузи план."
            )

            st.stop()

        try:

            img = load_image(file)

        except Exception as error:

            st.error(
                f"Ошибка загрузки: {error}"
            )

            st.stop()

        with st.expander(
            "Предпросмотр плана",
            expanded=True
        ):

            st.image(
                img,
                use_container_width=True
            )

        with st.spinner(
            "PLANWISE AI анализирует план..."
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

                prompt_text = (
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
                        prompt_text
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

        # Результаты

        st.divider()

        st.header("📊 Результаты анализа")

        st.subheader("Общий вывод")

        st.info(
            result.get("summary", "")
        )

        rooms = result.get("rooms", [])

        known_areas = [
            parse_area(room.get("area_m2"))
            for room in rooms
        ]

        total_area = sum(
            area for area in known_areas
            if area is not None
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Количество помещений",
            len(rooms)
        )

        col2.metric(
            "Суммарная известная площадь",
            f"{total_area:.1f} м²"
        )

        # Помещения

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

        # Связи

        connections = result.get(
            "connections", []
        )

        with st.expander(
            f"🔗 Связи между помещениями ({len(connections)})"
        ):

            if connections:

                for connection in connections:

                    if isinstance(connection, dict):

                        st.write(
                            f"• {connection.get('from', '')} "
                            f"→ {connection.get('to', '')}"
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

        # Проблемы

        st.subheader("⚠️ Возможные проблемы")

        problems = result.get(
            "problems", []
        )

        if problems:

            for problem in problems:

                with st.container(border=True):

                    st.markdown(
                        f"**Уровень: {problem.get('severity')}**"
                    )

                    st.write(
                        problem.get("issue", "")
                    )

                    st.info(
                        "Рекомендация: "
                        + str(problem.get("advice", ""))
                    )

        else:

            st.success(
                "ИИ не указал проблем."
            )

        # Рекомендации

        st.subheader("💡 Рекомендации")

        recommendations = result.get(
            "recommendations", []
        )

        if recommendations:

            for i, recommendation in enumerate(
                recommendations, 1
            ):

           st.markdown("""
            <div class="section-card">

        <h2>PLANWISE AI</h2>

        <div style="color:#dedada; font-size:17px;">

            Интеллектуальная веб-платформа для предварительного

            анализа архитектурных планов.

        </div>

    </div>

    """, unsafe_allow_html=True)

        else:

            st.info(
                "Рекомендации отсутствуют."
            )

        # Нормативная проверка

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
                    "Тип здания не определён. "
                    "Проверка не выполнена."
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

        # Скачивание

        st.divider()

        st.download_button(
            "⬇️ Скачать отчёт",
            to_md(result, norm_result),
            file_name="planwise_report.md",
            mime="text/markdown",
            use_container_width=True
        )

        st.caption(
            "Результаты предварительные и требуют проверки специалистом."
        )


# =====================================================
# 12. НОРМАТИВЫ РК
# =====================================================

elif page == "Нормативы РК":

    st.title("📚 Нормативная база Казахстана")

    st.write(
        "Справочный раздел с нормативными документами "
        "для архитектурного проектирования."
    )

    st.warning(
        "Документы в этом разделе представлены как справочная информация. "
        "Не все положения подключены к автоматической проверке."
    )

    st.subheader("Документы проекта")

    documents = [
        {
            "name": "СП РК 3.02-101-2012",
            "description": (
                "Жилые здания. Документ указан "
                "в текущем наборе правил проекта."
            ),
            "status": "Подключён частично"
        },
        {
            "name": "Нормативы пожарной безопасности",
            "description": (
                "Требования к эвакуации, путям выхода "
                "и пожарной безопасности зданий."
            ),
            "status": "Автоматическая проверка не подключена"
        },
        {
            "name": "Нормативы доступности зданий",
            "description": (
                "Требования к доступной среде, входам, "
                "пандусам и путям передвижения."
            ),
            "status": "Автоматическая проверка не подключена"
        },
        {
            "name": "Нормативы естественного освещения",
            "description": (
                "Требования к естественному освещению "
                "и параметрам окон."
            ),
            "status": "Требуется сверка документов"
        }
    ]

    for document in documents:

        with st.container(border=True):

            st.markdown(
                f"### {document['name']}"
            )

            st.write(
                document["description"]
            )

            st.caption(
                "Статус: " + document["status"]
            )

    st.divider()

    st.subheader("Что проверяет текущий модуль")

    checks = [
        "Минимальная площадь гостиной по имеющимся правилам.",
        "Минимальная площадь кухни по имеющимся правилам.",
        "Соотношение площади окон и площади пола."
    ]

    for check in checks:

        st.markdown(
            f"• {check}"
        )

    st.info(
        "Правила хранятся в residential_layout_rules.json. "
        "Полная сверка с актуальными редакциями документов "
        "и юридическая проверка ещё требуются."
    )

    st.link_button(
        "Открыть нормативный фонд",
        "https://normativ.kz/"
    )


# =====================================================
# 13. КАЛЬКУЛЯТОР
# =====================================================

elif page == "Калькулятор":

    st.title("📐 Калькулятор архитектора")

    st.write(
        "Инструменты для расчёта масштаба, размеров и площадей."
    )

    st.subheader("Перевод масштаба")

    scale = st.selectbox(
        "Масштаб чертежа",
        [20, 25, 50, 100, 125, 200, 500],
        index=3,
        format_func=lambda x: f"1:{x}"
    )

    drawing_cm = st.number_input(
        "Размер на чертеже, см",
        min_value=0.0,
        value=5.0,
        step=0.1
    )

    real_cm = drawing_cm * scale

    st.metric(
        "Реальный размер",
        f"{real_cm:.1f} см"
    )

    st.metric(
        "Реальный размер в метрах",
        f"{real_cm / 100:.3f} м"
    )

    st.divider()

    st.subheader("Расчёт площади помещения")

    col1, col2 = st.columns(2)

    with col1:

        length = st.number_input(
            "Длина, м",
            min_value=0.0,
            value=5.0,
            step=0.1,
            key="room_length"
        )

    with col2:

        width = st.number_input(
            "Ширина, м",
            min_value=0.0,
            value=4.0,
            step=0.1,
            key="room_width"
        )

    st.metric(
        "Площадь помещения",
        f"{length * width:.2f} м²"
    )

    st.divider()

    st.subheader("Перевод единиц")

    value_mm = st.number_input(
        "Размер в миллиметрах",
        min_value=0.0,
        value=2500.0,
        step=100.0
    )

    st.metric(
        "Сантиметры",
        f"{value_mm / 10:.1f} см"
    )

    st.metric(
        "Метры",
        f"{value_mm / 1000:.3f} м"
    )


# =====================================================
# 14. СПРАВОЧНИК
# =====================================================

elif page == "Справочник":

    st.title("📖 Архитектурный справочник")

    st.write(
        "Краткие материалы и термины "
        "для студентов архитектурных специальностей."
    )

    topics = {

        "Основные термины": [

            (
                "План",
                "Чертёж горизонтального сечения здания."
            ),

            (
                "Фасад",
                "Изображение внешнего вида здания."
            ),

            (
                "Разрез",
                "Вертикальное сечение здания."
            ),

            (
                "Экспликация",
                "Перечень помещений с их номерами и характеристиками."
            ),

            (
                "Генеральный план",
                "План размещения здания на участке."
            )
        ],

        "Элементы здания": [

            (
                "Фундамент",
                "Конструкция, передающая нагрузку здания на основание."
            ),

            (
                "Колонна",
                "Вертикальный несущий конструктивный элемент."
            ),

            (
                "Балка",
                "Горизонтальный несущий элемент."
            ),

            (
                "Перекрытие",
                "Конструкция, разделяющая этажи."
            ),

            (
                "Несущая стена",
                "Стена, воспринимающая нагрузки здания."
            )
        ],

        "Архитектурные чертежи": [

            (
                "Ось",
                "Условная линия для привязки конструкций."
            ),

            (
                "Размерная линия",
                "Линия для обозначения размеров."
            ),

            (
                "Отметка",
                "Числовое обозначение высоты или уровня."
            ),

            (
                "Масштаб",
                "Отношение размера изображения к реальному размеру."
            )
        ]
    }

    topic = st.selectbox(
        "Выбери категорию",
        list(topics.keys())
    )

    for name, description in topics[topic]:

        with st.container(border=True):

            st.markdown(
                f"**{name}**"
            )

            st.write(
                description
            )

    st.divider()

    st.subheader("Популярные масштабы")

    st.table([
        {
            "Масштаб": "1:50",
            "Применение": "Детальные планы"
        },
        {
            "Масштаб": "1:100",
            "Применение": "Планы этажей"
        },
        {
            "Масштаб": "1:125",
            "Применение": "Учебные макеты и чертежи"
        },
        {
            "Масштаб": "1:200",
            "Применение": "Общие планы"
        },
        {
            "Масштаб": "1:500",
            "Применение": "Генеральные планы"
        }
    ])


# =====================================================
# 15. КАК РАБОТАЕТ СИСТЕМА
# =====================================================

elif page == "Как работает":

    st.title("⚙️ Как работает PLANWISE AI")

    st.write(
        "Система анализирует архитектурный план "
        "в несколько этапов."
    )

    steps = [

        (
            "01",
            "Загрузка плана",
            "Пользователь загружает изображение JPG, PNG или PDF."
        ),

        (
            "02",
            "Обработка изображения",
            "OpenCV используется для улучшения контраста изображения."
        ),

        (
            "03",
            "Анализ Gemini",
            "Модель анализирует помещения, площади, связи и возможные проблемы."
        ),

        (
            "04",
            "Формирование результатов",
            "Система выводит таблицу помещений, рекомендации и общий вывод."
        ),

        (
            "05",
            "Нормативная проверка",
            "NormChecker выполняет частичную проверку по доступным правилам."
        )
    ]

    for number, title, description in steps:

        st.markdown(
            f"""
            <div class="section-card">
                <h2>{number}</h2>
                <h3>{title}</h3>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Используемые технологии")

    technologies = [
        "Python",
        "Streamlit",
        "Google Gemini API",
        "OpenCV",
        "PyMuPDF",
        "NumPy",
        "YOLO11n",
        "JSON"
    ]

    cols = st.columns(4)

    for i, technology in enumerate(technologies):

        with cols[i % 4]:

            st.markdown(
                f"""
                <div class="section-card"
                     style="text-align:center;">
                    <b>{technology}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.info(
        "YOLO11n подготовлена для распознавания объектов "
        "на архитектурных изображениях. Её полноценная интеграция "
        "в основной процесс анализа требует доработки."
    )


# =====================================================
# 16. О ПРОЕКТЕ
# =====================================================

elif page == "О проекте":

    st.title("ℹ️ О проекте PLANWISE AI")

    st.markdown("""
    <div class="section-card">
        <h2>PLANWISE AI</h2>

        <p>
        Интеллектуальная веб-платформа для предварительного
        анализа архитектурных планов.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Цель проекта")

    st.write(
        "Упростить предварительный анализ архитектурных планов "
        "и помочь студентам и начинающим специалистам выявлять "
        "планировочные проблемы."
    )

    st.divider()

    st.subheader("Команда")

    st.markdown("""
    <div class="section-card">
        <h3>ARCHMIND</h3>
        Команда разработчиков проекта PLANWISE AI.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Технологии проекта")

    technologies = [
        (
            "Python",
            "Основной язык программирования."
        ),
        (
            "Streamlit",
            "Создание веб-интерфейса."
        ),
        (
            "Google Gemini API",
            "Анализ архитектурных планов."
        ),
        (
            "OpenCV",
            "Обработка изображений."
        ),
        (
            "PyMuPDF",
            "Обработка PDF-файлов."
        ),
        (
            "NumPy",
            "Работа с массивами изображений."
        ),
        (
            "YOLO11n",
            "Модель компьютерного зрения для распознавания объектов."
        ),
        (
            "JSON",
            "Хранение нормативных правил."
        )
    ]

    for name, description in technologies:

        with st.container(border=True):

            st.markdown(
                f"**{name}**"
            )

            st.caption(
                description
            )

    st.divider()

    st.subheader("Ссылки проекта")

    st.link_button(
        "GitHub проекта",
        "https://github.com/inkarzhuzbai02-cloud/planwise-ai"
    )

    st.link_button(
        "Открыть PLANWISE AI",
        "https://planwise-ai-kz.streamlit.app"
    )


# =====================================================
# 17. ПОДВАЛ
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <b>PLANWISE AI · ARCHMIND</b>
        <br>
        Интеллектуальная платформа для анализа архитектурных планов
        <br><br>
        © 2026 PLANWISE AI
    </div>
    """,
    unsafe_allow_html=True
)
