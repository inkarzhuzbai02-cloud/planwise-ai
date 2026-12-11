
import io
import os
import json
import re

import streamlit as st
import fitz
import cv2
import numpy as np

from PIL import Image
from google import genai
from google.genai import types


# =====================================================
# НАСТРОЙКИ
# =====================================================

st.set_page_config(
    page_title="PLANWISE AI",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL = "gemini-3.6-flash"


# =====================================================
# СТИЛИ
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #171318;
        color: #F4EDF0;
    }

    [data-testid="stHeader"] {
        background-color: #171318;
    }

    h1, h2, h3 {
        color: #F5EAF0 !important;
    }

    p, label, span {
        color: #E7DDE2;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #F4DCE5;
        margin-bottom: 0;
    }

    .subtitle {
        color: #BCAAB3;
        font-size: 15px;
        margin-top: 5px;
        margin-bottom: 25px;
    }

    .section-card {
        background: #261E25;
        border: 1px solid #493641;
        border-radius: 13px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .small-muted {
        color: #BCAAB3;
        font-size: 13px;
    }

    div.stButton > button {
        width: 100%;
        min-height: 48px;
        border-radius: 10px;
        border: 1px solid #69404B;
        background-color: #261E25;
        color: #F4EDF0;
        font-weight: 600;
        font-size: 13px;
    }

    div.stButton > button:hover {
        background-color: #713C50;
        border-color: #BD8296;
        color: white;
    }

    div.stButton > button[kind="primary"] {
        background-color: #713C50;
        border-color: #BD8296;
        color: white;
    }

    div[data-testid="stMetric"] {
        background: #261E25;
        border: 1px solid #493641;
        padding: 14px;
        border-radius: 12px;
    }

    div[data-testid="stFileUploader"] {
        background: #261E25;
        border-radius: 12px;
        padding: 10px;
    }

    .stTextArea textarea,
    .stTextInput input,
    .stNumberInput input {
        background-color: #261E25 !important;
        color: white !important;
    }

    hr {
        border-color: #493641;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# GEMINI API
# =====================================================

def get_api_key():
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None

    return key


def get_client():
    api_key = get_api_key()

    if not api_key:
        st.error(
            "Не найден GEMINI_API_KEY. "
            "Добавь ключ в Secrets проекта Streamlit."
        )
        return None

    try:
        return genai.Client(api_key=api_key)
    except Exception as error:
        st.error(f"Ошибка подключения к Gemini: {error}")
        return None


def generate_answer(prompt, image=None):
    client = get_client()

    if client is None:
        return None

    try:
        if image is not None:
            image_part = types.Part.from_bytes(
                data=image,
                mime_type="image/jpeg"
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=[prompt, image_part]
            )
        else:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt
            )

        return response.text

    except Exception as error:
        st.error(f"Ошибка Gemini API: {error}")
        return None


# =====================================================
# ОБРАБОТКА ФАЙЛОВ
# =====================================================

def load_image(uploaded_file):
    try:
        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name.lower()

        if filename.endswith(".pdf"):
            document = fitz.open(
                stream=file_bytes,
                filetype="pdf"
            )

            if len(document) == 0:
                raise ValueError("PDF-файл пустой.")

            page = document.load_page(0)

            pix = page.get_pixmap(
                matrix=fitz.Matrix(2, 2),
                alpha=False
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

        else:
            image = Image.open(
                io.BytesIO(file_bytes)
            ).convert("RGB")

        image.thumbnail((1800, 1800))

        return image

    except Exception as error:
        st.error(f"Не удалось открыть файл: {error}")
        return None


def enhance(image):
    try:
        img_array = np.array(image)

        lab = cv2.cvtColor(
            img_array,
            cv2.COLOR_RGB2LAB
        )

        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        improved_l = clahe.apply(l_channel)

        merged = cv2.merge([
            improved_l,
            a_channel,
            b_channel
        ])

        result = cv2.cvtColor(
            merged,
            cv2.COLOR_LAB2RGB
        )

        return Image.fromarray(result)

    except Exception:
        return image


def image_to_bytes(image):
    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90
    )

    return buffer.getvalue()


# =====================================================
# РАБОТА С JSON
# =====================================================

def extract_json(text):
    if not text:
        raise ValueError("ИИ вернул пустой ответ.")

    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned
    )

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("В ответе ИИ не найден JSON.")

    return json.loads(cleaned[start:end + 1])


def safe_list(value):
    if isinstance(value, list):
        return value

    if value is None:
        return []

    return [value]


def safe_text(value, default="Не указано"):
    if value is None or value == "":
        return default

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            ensure_ascii=False
        )

    return str(value)


# =====================================================
# ПРОМПТ АНАЛИЗА ПЛАНА
# =====================================================

PLAN_PROMPT = """
Ты опытный архитектор-консультант.

Твоя задача: проанализировать загруженный архитектурный план.

Учитывай:
- функциональное зонирование;
- состав помещений;
- примерные площади помещений, если их удаётся определить;
- взаимосвязь помещений;
- удобство передвижения;
- расположение входов и проходов;
- логичность планировочного решения;
- естественное освещение, если оно читается на чертеже;
- возможные ошибки и недостатки планировки.

Не выдумывай размеры и площади, если их нельзя определить по чертежу.
Если информация не читается, укажи это прямо.
Не утверждай, что выполнил проверку строительных нормативов.
Не выдавай предположения за точные измерения.

Верни результат строго в формате JSON:

{
    "summary": "Общая характеристика планировки",
    "apartment": {
        "building_type": "Тип здания",
        "total_area": "Общая площадь или неизвестно",
        "floors": "Количество этажей или неизвестно",
        "description": "Краткое описание"
    },
    "rooms": [
        {
            "name": "Название помещения",
            "area": "Площадь или неизвестно",
            "zone": "Общественная, приватная, хозяйственная или другая",
            "description": "Описание помещения"
        }
    ],
    "connections": [
        "Описание связи между помещениями"
    ],
    "problems": [
        {
            "severity": "Высокая, средняя или низкая",
            "issue": "Описание проблемы",
            "advice": "Рекомендация по исправлению"
        }
    ],
    "recommendations": [
        "Рекомендация"
    ]
}

Если проблема не обнаружена, верни пустой список.
Ответ должен содержать только JSON.
"""


# =====================================================
# ОТЧЁТ В MARKDOWN
# =====================================================

def to_md(result):
    lines = []

    lines.append("# PLANWISE AI")
    lines.append("## Отчёт об анализе архитектурного плана")
    lines.append("")

    lines.append("### Общий анализ")
    lines.append(
        safe_text(result.get("summary"))
    )
    lines.append("")

    apartment = result.get("apartment", {})

    if isinstance(apartment, dict):
        lines.append("### Информация об объекте")

        for key, value in apartment.items():
            lines.append(
                f"- **{key}:** {safe_text(value)}"
            )

        lines.append("")

    lines.append("### Помещения")

    rooms = safe_list(result.get("rooms"))

    for room in rooms:
        if isinstance(room, dict):
            lines.append(
                f"- **{safe_text(room.get('name'))}**"
            )
            lines.append(
                f"  - Площадь: {safe_text(room.get('area'))}"
            )
            lines.append(
                f"  - Зона: {safe_text(room.get('zone'))}"
            )
            lines.append(
                f"  - Описание: {safe_text(room.get('description'))}"
            )

    lines.append("")
    lines.append("### Связи между помещениями")

    for connection in safe_list(result.get("connections")):
        lines.append(f"- {safe_text(connection)}")

    lines.append("")
    lines.append("### Обнаруженные проблемы")

    for problem in safe_list(result.get("problems")):
        if isinstance(problem, dict):
            lines.append(
                f"- **{safe_text(problem.get('severity'))}:** "
                f"{safe_text(problem.get('issue'))}"
            )
            lines.append(
                f"  - Совет: {safe_text(problem.get('advice'))}"
            )
        else:
            lines.append(f"- {safe_text(problem)}")

    lines.append("")
    lines.append("### Рекомендации")

    for recommendation in safe_list(
        result.get("recommendations")
    ):
        lines.append(f"- {safe_text(recommendation)}")

    return "\n".join(lines)


# =====================================================
# ОТОБРАЖЕНИЕ РЕЗУЛЬТАТОВ
# =====================================================

def show_analysis(result):
    st.markdown("## Результат анализа")

    st.markdown(
        f"""
        <div class="section-card">
            <h3>Общая характеристика</h3>
            <p>{safe_text(result.get("summary"))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    apartment = result.get("apartment", {})

    if isinstance(apartment, dict):
        st.subheader("Информация об объекте")

        columns = st.columns(2)

        fields = [
            ("Тип здания", "building_type"),
            ("Общая площадь", "total_area"),
            ("Количество этажей", "floors"),
            ("Описание", "description")
        ]

        for index, (label, key) in enumerate(fields):
            with columns[index % 2]:
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div class="small-muted">{label}</div>
                        <b>{safe_text(apartment.get(key))}</b>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.subheader("Помещения")

    rooms = safe_list(result.get("rooms"))

    if rooms:
        for index, room in enumerate(rooms, 1):
            if not isinstance(room, dict):
                continue

            st.markdown(
                f"""
                <div class="section-card">
                    <h4>{index}. {safe_text(room.get("name"))}</h4>
                    <p><b>Площадь:</b> {safe_text(room.get("area"))}</p>
                    <p><b>Функциональная зона:</b> {safe_text(room.get("zone"))}</p>
                    <p>{safe_text(room.get("description"))}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("Помещения не определены.")

    st.subheader("Связи между помещениями")

    connections = safe_list(
        result.get("connections")
    )

    if connections:
        for connection in connections:
            st.markdown(
                f"- {safe_text(connection)}"
            )
    else:
        st.info("Связи не указаны.")

    st.subheader("Обнаруженные проблемы")

    problems = safe_list(
        result.get("problems")
    )

    if problems:
        for index, problem in enumerate(problems, 1):
            if isinstance(problem, dict):
                severity = safe_text(
                    problem.get("severity")
                )

                st.markdown(
                    f"""
                    <div class="section-card">
                        <h4>{index}. {severity}</h4>
                        <p><b>Проблема:</b> {safe_text(problem.get("issue"))}</p>
                        <p><b>Рекомендация:</b> {safe_text(problem.get("advice"))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"- {safe_text(problem)}"
                )
    else:
        st.success("ИИ не выявил явных проблем по доступной информации.")

    st.subheader("Рекомендации")

    recommendations = safe_list(
        result.get("recommendations")
    )

    if recommendations:
        for index, recommendation in enumerate(
            recommendations,
            1
        ):
            st.markdown(
                f"""
                <div class="section-card">
                    <b>{index}.</b> {safe_text(recommendation)}
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("Рекомендации отсутствуют.")

    st.divider()

    report = to_md(result)

    st.download_button(
        label="Скачать отчёт",
        data=report.encode("utf-8"),
        file_name="planwise_report.md",
        mime="text/markdown",
        use_container_width=True
    )


# =====================================================
# ВЕРХНЕЕ МЕНЮ
# =====================================================

st.markdown(
    '<div class="main-title">PLANWISE AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-помощник для архитектурного проектирования</div>',
    unsafe_allow_html=True
)

pages = [
    "Анализ плана",
    "ИИ-архитектор",
    "Планировщик",
    "Генератор идей",
    "Инструменты",
    "Справочник"
]

if "current_page" not in st.session_state:
    st.session_state.current_page = "Анализ плана"

columns = st.columns(6)

for index, page_name in enumerate(pages):
    with columns[index]:
        if st.button(
            page_name,
            key=f"nav_{index}",
            type=(
                "primary"
                if st.session_state.current_page == page_name
                else "secondary"
            ),
            use_container_width=True
        ):
            st.session_state.current_page = page_name

page = st.session_state.current_page

st.divider()


# =====================================================
# СТРАНИЦА 1. АНАЛИЗ ПЛАНА
# =====================================================

if page == "Анализ плана":

    st.header("Анализ архитектурного плана")

    st.write(
        "Загрузи чертёж или планировку. "
        "ИИ изучит помещения, функциональные зоны, "
        "связи и возможные недостатки."
    )

    uploaded_file = st.file_uploader(
        "Загрузи план",
        type=["jpg", "jpeg", "png", "pdf"],
        key="plan_upload"
    )

    requirements = st.text_area(
        "Дополнительные требования",
        placeholder=(
            "Например: двухэтажный жилой дом, "
            "нужна оценка функционального зонирования..."
        ),
        height=100
    )

    improve_image = st.checkbox(
        "Улучшить контраст изображения перед анализом",
        value=True
    )

    if uploaded_file:
        image = load_image(uploaded_file)

        if image is not None:
            st.subheader("Загруженный чертёж")

            st.image(
                image,
                use_container_width=True
            )

            if st.button(
                "Начать анализ",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "ИИ анализирует архитектурный план..."
                ):

                    processed_image = (
                        enhance(image)
                        if improve_image
                        else image
                    )

                    image_bytes = image_to_bytes(
                        processed_image
                    )

                    prompt = (
                        PLAN_PROMPT
                        + "\n\nДополнительные требования пользователя:\n"
                        + (
                            requirements
                            if requirements.strip()
                            else "Не указаны."
                        )
                    )

                    answer = generate_answer(
                        prompt,
                        image_bytes
                    )

                    if answer:
                        try:
                            result = extract_json(answer)

                            st.session_state.plan_result = result

                        except Exception as error:
                            st.error(
                                f"Не удалось обработать результат: {error}"
                            )
                            st.text_area(
                                "Ответ ИИ",
                                answer,
                                height=300
                            )

    if st.session_state.get("plan_result"):
        st.divider()
        show_analysis(
            st.session_state.plan_result
        )


# =====================================================
# СТРАНИЦА 2. ИИ-АРХИТЕКТОР
# =====================================================

elif page == "ИИ-архитектор":

    st.header("Чат с ИИ-архитектором")

    st.write(
        "Задавай вопросы по архитектуре, планировкам, "
        "композиции, материалам и проектированию."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if st.button(
        "Очистить переписку",
        use_container_width=True
    ):
        st.session_state.chat_history = []
        st.rerun()

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_message = st.chat_input(
        "Напиши свой вопрос..."
    )

    if user_message:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_message
        })

        with st.chat_message("user"):
            st.markdown(user_message)

        conversation = []

        for message in st.session_state.chat_history[-12:]:
            role = (
                "Пользователь"
                if message["role"] == "user"
                else "ИИ-архитектор"
            )

            conversation.append(
                f"{role}: {message['content']}"
            )

        chat_prompt = """
Ты профессиональный ИИ-архитектор и консультант.

Ты помогаешь студентам архитектурных специальностей
и начинающим архитекторам.

Отвечай понятно и структурированно.
Объясняй архитектурные термины.
Помогай с планировками, зонированием,
композицией, фасадами, материалами и чертежами.
Если пользователь просит расчёт, показывай формулу
и ход решения.
Не выдумывай нормативные требования.

История переписки:
""" + "\n\n".join(conversation)

        with st.chat_message("assistant"):

            with st.spinner("ИИ готовит ответ..."):
                answer = generate_answer(chat_prompt)

                if answer:
                    st.markdown(answer)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })


# =====================================================
# СТРАНИЦА 3. ПЛАНИРОВЩИК
# =====================================================

elif page == "Планировщик":

    st.header("Планировочный помощник")

    st.write(
        "Укажи параметры объекта, чтобы получить "
        "предложение по составу помещений и их зонированию."
    )

    building_type = st.selectbox(
        "Тип объекта",
        [
            "Индивидуальный жилой дом",
            "Квартира",
            "Общественное здание",
            "Кафе или ресторан",
            "Выставочный павильон",
            "Образовательное здание",
            "Офис",
            "Другое"
        ]
    )

    total_area = st.number_input(
        "Желаемая общая площадь, м²",
        min_value=10.0,
        max_value=10000.0,
        value=120.0,
        step=5.0
    )

    floors = st.selectbox(
        "Количество этажей",
        [1, 2, 3, 4, 5, 6, 7, 8]
    )

    rooms_input = st.text_area(
        "Какие помещения нужны?",
        placeholder=(
            "Например: гостиная, кухня, спальня, "
            "санузел, гардеробная, терраса..."
        ),
        height=110
    )

    special_requirements = st.text_area(
        "Дополнительные пожелания",
        placeholder=(
            "Например: панорамные окна, открытая кухня, "
            "отдельный вход, терраса..."
        ),
        height=90
    )

    if st.button(
        "Создать планировочное предложение",
        type="primary",
        use_container_width=True
    ):

        if not rooms_input.strip():
            st.warning(
                "Укажи список необходимых помещений."
            )
        else:

            prompt = f"""
Ты архитектор-проектировщик.

Составь предварительное планировочное предложение.

Тип объекта: {building_type}
Общая площадь: {total_area} м²
Количество этажей: {floors}
Необходимые помещения: {rooms_input}
Дополнительные пожелания: {special_requirements}

Предложи:
1. Состав помещений.
2. Примерную площадь каждого помещения.
3. Функциональные зоны.
4. Связи между помещениями.
5. Распределение по этажам.
6. Рекомендации по планировке.

Проверь, чтобы сумма предложенных площадей
не превышала заданную общую площадь.
Оставь отдельную часть площади под стены,
перегородки и коммуникации.
Укажи, что площади являются предварительными
и требуют проверки при проектировании.

Оформи ответ с заголовками и таблицей.
"""

            with st.spinner(
                "Подбираю состав помещений..."
            ):
                answer = generate_answer(prompt)

                if answer:
                    st.markdown("## Планировочное предложение")
                    st.markdown(answer)


# =====================================================
# СТРАНИЦА 4. ГЕНЕРАТОР ИДЕЙ
# =====================================================

elif page == "Генератор идей":

    st.header("Генератор архитектурных идей")

    st.write(
        "Создай концепцию здания, фасада или "
        "архитектурного пространства."
    )

    project_type = st.selectbox(
        "Тип проекта",
        [
            "Жилой дом",
            "Общественное здание",
            "Выставочный павильон",
            "Кафе",
            "Музей",
            "Образовательное здание",
            "Малые архитектурные формы",
            "Ландшафтный объект"
        ]
    )

    project_location = st.text_input(
        "Место расположения",
        placeholder="Например: Алматы, Казахстан"
    )

    style = st.selectbox(
        "Архитектурный стиль",
        [
            "Современный",
            "Минимализм",
            "Хай-тек",
            "Бионическая архитектура",
            "Неофутуризм",
            "Эко-архитектура",
            "Деконструктивизм",
            "Национальный современный стиль",
            "Смешанный стиль"
        ]
    )

    project_purpose = st.text_area(
        "Назначение и идея проекта",
        placeholder=(
            "Опиши функцию здания, целевую аудиторию "
            "и основную задумку."
        ),
        height=100
    )

    if st.button(
        "Сгенерировать концепцию",
        type="primary",
        use_container_width=True
    ):

        prompt = f"""
Ты опытный архитектор и специалист по концептуальному проектированию.

Разработай архитектурную концепцию.

Тип проекта: {project_type}
Расположение: {project_location or "Не указано"}
Стиль: {style}
Назначение и идея: {project_purpose or "Предложи самостоятельно"}

Структура ответа:

1. Название концепции.
2. Основная архитектурная идея.
3. Образ и форма здания.
4. Функциональное зонирование.
5. Материалы фасада.
6. Цветовая палитра.
7. Естественное освещение.
8. Ландшафтное решение.
9. Особенности архитектуры.
10. Ключевые элементы, которые стоит показать на макете.

Предлагай конкретные архитектурные решения.
"""

        with st.spinner(
            "Разрабатываю архитектурную концепцию..."
        ):
            answer = generate_answer(prompt)

            if answer:
                st.markdown("## Архитектурная концепция")
                st.markdown(answer)


# =====================================================
# СТРАНИЦА 5. ИНСТРУМЕНТЫ
# =====================================================

elif page == "Инструменты":

    st.header("Инструменты архитектора")

    tool_tabs = st.tabs([
        "Масштаб",
        "Площадь",
        "Единицы измерения"
    ])

    # ---------------------------------------------
    # МАСШТАБ
    # ---------------------------------------------

    with tool_tabs[0]:

        st.subheader("Перевод размеров по масштабу")

        scale_options = {
            "1:50": 50,
            "1:100": 100,
            "1:125": 125,
            "1:200": 200,
            "1:250": 250,
            "1:500": 500,
            "1:1000": 1000
        }

        scale_name = st.selectbox(
            "Масштаб чертежа",
            list(scale_options.keys())
        )

        drawing_value = st.number_input(
            "Размер на чертеже, см",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

        scale_value = scale_options[scale_name]

        real_value = drawing_value * scale_value

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Реальный размер",
                f"{real_value / 100:.2f} м"
            )

        with col2:
            st.metric(
                "Реальный размер",
                f"{real_value:.0f} см"
            )

        st.caption(
            "Формула: размер на чертеже × знаменатель масштаба."
        )

        st.divider()

        st.subheader("Перевод из одного масштаба в другой")

        source_scale = st.selectbox(
            "Исходный масштаб",
            list(scale_options.keys()),
            index=2
        )

        target_scale = st.selectbox(
            "Новый масштаб",
            list(scale_options.keys()),
            index=1
        )

        source_length = st.number_input(
            "Исходная длина, см",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

        converted_length = (
            source_length
            * scale_options[source_scale]
            / scale_options[target_scale]
        )

        st.metric(
            "Размер в новом масштабе",
            f"{converted_length:.2f} см"
        )

    # ---------------------------------------------
    # ПЛОЩАДЬ
    # ---------------------------------------------

    with tool_tabs[1]:

        st.subheader("Калькулятор площади")

        length = st.number_input(
            "Длина, м",
            min_value=0.0,
            value=5.0,
            step=0.1,
            key="area_length"
        )

        width = st.number_input(
            "Ширина, м",
            min_value=0.0,
            value=4.0,
            step=0.1,
            key="area_width"
        )

        area = length * width

        st.metric(
            "Площадь прямоугольника",
            f"{area:.2f} м²"
        )

        st.caption(
            "Формула: длина × ширина."
        )

    # ---------------------------------------------
    # ЕДИНИЦЫ ИЗМЕРЕНИЯ
    # ---------------------------------------------

    with tool_tabs[2]:

        st.subheader("Перевод единиц измерения")

        unit_value = st.number_input(
            "Значение",
            min_value=0.0,
            value=100.0,
            step=1.0
        )

        unit_type = st.selectbox(
            "Выбери перевод",
            [
                "Метры в сантиметры",
                "Сантиметры в метры",
                "Сантиметры в миллиметры",
                "Миллиметры в сантиметры",
                "Метры в миллиметры",
                "Миллиметры в метры"
            ]
        )

        conversions = {
            "Метры в сантиметры": unit_value * 100,
            "Сантиметры в метры": unit_value / 100,
            "Сантиметры в миллиметры": unit_value * 10,
            "Миллиметры в сантиметры": unit_value / 10,
            "Метры в миллиметры": unit_value * 1000,
            "Миллиметры в метры": unit_value / 1000
        }

        st.metric(
            "Результат",
            f"{conversions[unit_type]:.3f}"
        )


# =====================================================
# СТРАНИЦА 6. СПРАВОЧНИК
# =====================================================

elif page == "Справочник":

    st.header("Архитектурный справочник")

    st.write(
        "Краткие объяснения архитектурных терминов "
        "и основных понятий."
    )

    glossary = {
        "Архитектурная композиция":
            "Организация элементов здания или пространства "
            "в единую художественную систему.",

        "Функциональное зонирование":
            "Разделение пространства на зоны по их назначению.",

        "Генеральный план":
            "Чертёж участка с расположением зданий, "
            "проездов, дорожек и благоустройства.",

        "Ситуационный план":
            "Схема расположения проектируемого объекта "
            "относительно окружающей территории.",

        "Экспликация":
            "Перечень помещений с их номерами, названиями "
            "и площадями.",

        "Аннотация":
            "Краткое описание архитектурного проекта, "
            "его назначения и основных решений.",

        "Фасад":
            "Внешняя сторона здания, изображённая "
            "в ортогональной проекции.",

        "Разрез":
            "Изображение здания, полученное условным "
            "вертикальным рассечением.",

        "План здания":
            "Изображение здания в горизонтальном сечении.",

        "Аксонометрия":
            "Способ изображения объёмного объекта "
            "на плоскости с сохранением трёх измерений.",

        "Несущие конструкции":
            "Элементы здания, которые воспринимают "
            "и передают нагрузки.",

        "Малые архитектурные формы":
            "Небольшие объекты благоустройства: скамейки, "
            "навесы, беседки, фонтаны и другие элементы.",

        "Инсоляция":
            "Облучение помещений и территории прямыми "
            "солнечными лучами.",

        "Эргономика":
            "Организация пространства с учётом удобства "
            "и потребностей человека.",

        "Масштаб":
            "Отношение размера изображения к реальному "
            "размеру объекта."
    }

    search_term = st.text_input(
        "Поиск термина",
        placeholder="Например: фасад, разрез, инсоляция..."
    )

    for term, definition in glossary.items():

        if (
            not search_term
            or search_term.lower() in term.lower()
            or search_term.lower() in definition.lower()
        ):

            with st.expander(term):
                st.write(definition)

    st.divider()

    st.subheader("Популярные масштабы")

    scale_data = [
        ("1:50", "1 см на чертеже = 0,5 м"),
        ("1:100", "1 см на чертеже = 1 м"),
        ("1:125", "1 см на чертеже = 1,25 м"),
        ("1:200", "1 см на чертеже = 2 м"),
        ("1:500", "1 см на чертеже = 5 м"),
        ("1:1000", "1 см на чертеже = 10 м")
    ]

    for scale, description in scale_data:
        st.markdown(
            f"- **{scale}**: {description}"
        )


# =====================================================
# ПОДВАЛ
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <div style="color:#D9B7C5; font-weight:700;">
            PLANWISE AI
        </div>
        <div style="color:#9C8992; font-size:12px;">
            AI assistant for architectural design
        </div>
        <div style="color:#75646C; font-size:11px; margin-top:8px;">
            ARCHMIND TEAM
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
