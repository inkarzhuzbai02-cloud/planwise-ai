import html
import io
import json
import os
import re

import cv2
import fitz
import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image


# =====================================================
# 1. НАСТРОЙКИ
# =====================================================

st.set_page_config(
    page_title="PLANWISE AI",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL = "gemini-3.6-flash"


# =====================================================
# 2. СВЕТЛАЯ ТЕМА И КОНТРАСТ ЭЛЕМЕНТОВ
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #FAF9F6;
    color: #1E293B;
}

[data-testid="stHeader"] {
    background-color: #FAF9F6;
}

.block-container {
    max-width: 1160px;
    padding-top: 1.25rem;
    padding-bottom: 5.5rem;
}

h1, h2, h3, h4 {
    color: #0F172A !important;
    letter-spacing: -0.015em;
}

p, label, span {
    color: #334155;
}

/* Возвращаем панель ввода чата в центр контейнера и делаем её читаемой */
div[data-testid="stChatInput"] {
    left: 0 !important;
    right: 0 !important;
    margin: 0 auto !important;
    max-width: 1160px !important;
    background-color: #FAF9F6 !important;
    padding-bottom: 12px !important;
}

div[data-testid="stChatInput"] > div {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    color: #0F172A !important;
}

div[data-testid="stChatInput"] textarea {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

/* Подписи над полями и плейсхолдеры */
.stTextArea label,
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stMultiSelect label {
    color: #0F172A !important;
    font-weight: 600 !important;
}

.stTextArea textarea,
.stTextInput input,
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder,
.stNumberInput input::placeholder {
    color: #64748B !important;
    -webkit-text-fill-color: #64748B !important;
    opacity: 1 !important;
}

/* Выпадающие списки (selectbox) */
div[data-baseweb="select"] > div,
div[data-baseweb="select"] input,
div[data-baseweb="select"] span,
div[data-baseweb="select"] div {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
}

div[data-baseweb="select"] > div {
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

ul[data-baseweb="menu"],
li[data-baseweb="option"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
}

li[data-baseweb="option"]:hover {
    background-color: #F0FDFA !important;
    color: #0F766E !important;
}

/* Обычные и primary-кнопки */
div.stButton > button {
    width: 100%;
    min-height: 42px;
    border-radius: 8px;
    border: 1px solid #CBD5E1;
    background-color: #FFFFFF;
    color: #0F172A;
    -webkit-text-fill-color: #0F172A;
    font-weight: 600;
    font-size: 13px;
    transition: all 0.15s ease;
}

div.stButton > button:hover {
    background-color: #F1F5F9;
    border-color: #0F766E;
    color: #0F766E;
    -webkit-text-fill-color: #0F766E;
}

div.stButton > button[kind="primary"],
div.stButton > button[kind="primary"] * {
    background-color: #0F766E !important;
    border-color: #0F766E !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="primary"]:hover,
div.stButton > button[kind="primary"]:hover * {
    background-color: #115E59 !important;
    border-color: #115E59 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Верхняя навигационная панель */
div[data-testid="stHorizontalBlock"].top-nav-bar {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 8px 12px;
    margin-bottom: 16px;
    align-items: center;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

div[data-testid="stHorizontalBlock"].top-nav-bar div.stButton > button {
    width: 100% !important;
    min-height: 36px;
    padding: 4px 6px !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    background-color: transparent !important;
    color: #475569 !important;
    -webkit-text-fill-color: #475569 !important;
    font-weight: 500 !important;
    font-size: 12px !important;
    white-space: nowrap !important;
    box-shadow: none !important;
}

div[data-testid="stHorizontalBlock"].top-nav-bar div.stButton > button:hover {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    border-bottom-color: #CBD5E1 !important;
}

div[data-testid="stHorizontalBlock"].top-nav-bar div.stButton > button[kind="primary"],
div[data-testid="stHorizontalBlock"].top-nav-bar div.stButton > button[kind="primary"] * {
    background-color: transparent !important;
    border-color: transparent !important;
    border-bottom: 2px solid #0F766E !important;
    color: #0F766E !important;
    -webkit-text-fill-color: #0F766E !important;
    font-weight: 700 !important;
}

.brand-mark {
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 800;
    font-size: 13px;
    color: #0F172A;
    white-space: nowrap;
}

.brand-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background-color: #0F766E;
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 800;
}

.section-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #CBD5E1;
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 12px;
}

.section-card-accent {
    border-left-color: #0F766E;
}

.card-title {
    font-size: 15px;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 6px;
}

.small-muted {
    color: #475569 !important;
    font-size: 12px;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 14px 16px;
    border-radius: 10px;
}

div[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #94A3B8;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

hr {
    border-color: #E2E8F0;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. GEMINI API
# =====================================================

def get_api_key():
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None

    return key


@st.cache_resource
def get_client(api_key):
    return genai.Client(api_key=api_key)


def generate_answer(prompt, image=None, max_tokens=1800):
    api_key = get_api_key()

    if not api_key:
        st.error(
            "Не найден GEMINI_API_KEY. "
            "Добавьте ключ в Secrets проекта Streamlit."
        )
        return None

    try:
        client = get_client(api_key)

        config = types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=max_tokens
        )

        if image is not None:
            image_part = types.Part.from_bytes(
                data=image,
                mime_type="image/jpeg"
            )

            response = client.models.generate_content(
                model=MODEL,
                contents=[prompt, image_part],
                config=config
            )
        else:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=config
            )

        return response.text

    except Exception as error:
        st.error(f"Ошибка Gemini API: {error}")
        return None


# =====================================================
# 4. ОБРАБОТКА ИЗОБРАЖЕНИЙ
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
                matrix=fitz.Matrix(1.5, 1.5),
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

        image.thumbnail((1200, 1200))

        return image

    except Exception as error:
        st.error(f"Не удалось открыть файл: {error}")
        return None


def image_to_bytes(image):
    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=80,
        optimize=True
    )

    return buffer.getvalue()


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


@st.cache_data(show_spinner=False)
def enhance_cached(image_bytes):
    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    result = enhance(image)

    return image_to_bytes(result)


# =====================================================
# 5. ОБРАБОТКА JSON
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


def safe_html(value, default="Не указано"):
    return html.escape(safe_text(value, default))


# =====================================================
# 6. ПРОМПТ АНАЛИЗА ПЛАНА
# =====================================================

PLAN_PROMPT = """
Ты опытный архитектор-консультант.

Проанализируй загруженный архитектурный план.

Оцени:
- функциональное зонирование;
- состав помещений;
- примерные площади, если они читаются;
- взаимосвязь помещений;
- удобство передвижения;
- расположение входов и проходов;
- логичность планировки;
- естественное освещение, если оно читается;
- возможные недостатки.

Не выдумывай размеры и площади.
Если информация не читается, укажи это.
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
            "zone": "Функциональная зона",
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
            "advice": "Рекомендация"
        }
    ],
    "recommendations": [
        "Рекомендация"
    ]
}

Ограничения:
- Не более 15 помещений.
- Не более 5 проблем.
- Не более 5 рекомендаций.
- Пиши кратко и конкретно.
- Если проблема не обнаружена, верни пустой список.
- Ответ должен содержать только JSON.
"""


# =====================================================
# 7. ФОРМИРОВАНИЕ ОТЧЁТА
# =====================================================

def to_md(result):
    lines = []

    lines.append("# PLANWISE AI")
    lines.append("## Отчёт об анализе архитектурного плана")
    lines.append("")

    lines.append("### Общий анализ")
    lines.append(safe_text(result.get("summary")))
    lines.append("")

    apartment = result.get("apartment", {})

    if isinstance(apartment, dict):
        lines.append("### Информация об объекте")

        for key, value in apartment.items():
            lines.append(f"- **{key}:** {safe_text(value)}")

        lines.append("")

    lines.append("### Помещения")

    for room in safe_list(result.get("rooms")):
        if isinstance(room, dict):
            lines.append(f"- **{safe_text(room.get('name'))}**")
            lines.append(f"  - Площадь: {safe_text(room.get('area'))}")
            lines.append(f"  - Зона: {safe_text(room.get('zone'))}")
            lines.append(f"  - Описание: {safe_text(room.get('description'))}")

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
            lines.append(f"  - Совет: {safe_text(problem.get('advice'))}")
        else:
            lines.append(f"- {safe_text(problem)}")

    lines.append("")
    lines.append("### Рекомендации")

    for recommendation in safe_list(result.get("recommendations")):
        lines.append(f"- {safe_text(recommendation)}")

    return "\n".join(lines)


# =====================================================
# 8. ОТОБРАЖЕНИЕ АНАЛИЗА
# =====================================================

def show_analysis(result):
    st.markdown("## Результат анализа")

    st.markdown(
        f"""
        <div class="section-card section-card-accent">
            <div class="small-muted">Сводка</div>
            <div class="card-title">Общая характеристика</div>
            <p style="margin-bottom:0;">{safe_html(result.get("summary"))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    apartment = result.get("apartment", {})

    if isinstance(apartment, dict):
        st.subheader("Информация об объекте")

        fields = [
            ("Тип здания", "building_type"),
            ("Общая площадь", "total_area"),
            ("Количество этажей", "floors"),
            ("Описание", "description")
        ]

        columns = st.columns(2)

        for index, (label, key) in enumerate(fields):
            with columns[index % 2]:
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div class="small-muted">{html.escape(label)}</div>
                        <b>{safe_html(apartment.get(key))}</b>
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
                    <div class="card-title">{index}. {safe_html(room.get("name"))}</div>
                    <p style="margin-bottom:4px;"><b>Площадь:</b> {safe_html(room.get("area"))}</p>
                    <p style="margin-bottom:4px;"><b>Функциональная зона:</b> {safe_html(room.get("zone"))}</p>
                    <p style="margin-bottom:0;">{safe_html(room.get("description"))}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("Помещения не определены.")

    st.subheader("Связи между помещениями")

    connections = safe_list(result.get("connections"))

    if connections:
        for connection in connections:
            st.markdown(f"- {safe_text(connection)}")
    else:
        st.info("Связи не указаны.")

    st.subheader("Обнаруженные проблемы")

    problems = safe_list(result.get("problems"))

    if problems:
        for index, problem in enumerate(problems, 1):
            if isinstance(problem, dict):
                severity = safe_html(problem.get("severity"))

                st.markdown(
                    f"""
                    <div class="section-card">
                        <div class="small-muted">Приоритет</div>
                        <div class="card-title">{index}. {severity}</div>
                        <p style="margin-bottom:4px;"><b>Проблема:</b> {safe_html(problem.get("issue"))}</p>
                        <p style="margin-bottom:0;"><b>Рекомендация:</b> {safe_html(problem.get("advice"))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(f"- {safe_text(problem)}")
    else:
        st.success(
            "ИИ не выявил явных проблем по доступной информации."
        )

    st.subheader("Рекомендации")

    recommendations = safe_list(result.get("recommendations"))

    if recommendations:
        for index, recommendation in enumerate(recommendations, 1):
            st.markdown(
                f"""
                <div class="section-card">
                    <b>{index}.</b> {safe_html(recommendation)}
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("Рекомендации отсутствуют.")

    st.divider()

    report = to_md(result)

    st.download_button(
        label="Скачать отчёт (.md)",
        data=report.encode("utf-8"),
        file_name="planwise_report.md",
        mime="text/markdown",
        use_container_width=True
    )


# =====================================================
# 9. ВЕРХНЯЯ НАВИГАЦИОННАЯ ПАНЕЛЬ
# =====================================================

pages = [
    "Анализ плана",
    "ИИ-архитектор",
    "Планировщик",
    "Генератор идей",
    "Бюджет проекта",
    "Инструменты",
    "Справочник"
]

if "current_page" not in st.session_state:
    st.session_state.current_page = "Анализ плана"

nav_cols = st.columns([1.4] + [1] * len(pages))

with nav_cols[0]:
    st.markdown(
        """
        <div class="brand-mark">
            <span class="brand-badge">PW</span>
            <span>PLANWISE AI</span>
        </div>
        """,
        unsafe_allow_html=True
    )

for idx, page_name in enumerate(pages):
    with nav_cols[idx + 1]:
        is_active = st.session_state.current_page == page_name
        if st.button(
            page_name,
            key=f"top_nav_{idx}",
            type="primary" if is_active else "secondary"
        ):
            st.session_state.current_page = page_name
            st.rerun()

st.markdown(
    """
    <script>
    const blocks = window.parent.document.querySelectorAll('div[data-testid="stHorizontalBlock"]');
    if (blocks.length > 0) {
        blocks[blocks.length - 1].classList.add('top-nav-bar');
    }
    </script>
    """,
    unsafe_allow_html=True
)

page = st.session_state.current_page

st.divider()


# =====================================================
# 10. АНАЛИЗ ПЛАНА
# =====================================================

if page == "Анализ плана":

    st.header("Анализ архитектурного плана")

    st.write(
        "Загрузите чертёж или планировку. "
        "Система оценит помещения, функциональные зоны, "
        "связи и возможные недостатки."
    )

    uploaded_file = st.file_uploader(
        "Загрузите план (изображение или PDF)",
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
                    original_bytes = image_to_bytes(image)

                    if improve_image:
                        image_bytes = enhance_cached(original_bytes)
                    else:
                        image_bytes = original_bytes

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
                        image_bytes,
                        max_tokens=2500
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
        show_analysis(st.session_state.plan_result)


# =====================================================
# 11. ИИ-АРХИТЕКТОР
# =====================================================

elif page == "ИИ-архитектор":

    st.header("Чат с ИИ-архитектором")

    st.write(
        "Задавайте вопросы по архитектуре, планировкам, "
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
        "Напишите свой вопрос..."
    )

    if user_message:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_message
        })

        with st.chat_message("user"):
            st.markdown(user_message)

        conversation = []

        for message in st.session_state.chat_history[-6:]:
            role = (
                "Пользователь"
                if message["role"] == "user"
                else "ИИ-архитектор"
            )
            conversation.append(f"{role}: {message['content']}")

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
Отвечай по существу и не повторяй вопрос.

История переписки:

""" + "\n\n".join(conversation)

        with st.chat_message("assistant"):
            with st.spinner("ИИ готовит ответ..."):
                answer = generate_answer(
                    chat_prompt,
                    max_tokens=1200
                )

                if answer:
                    st.markdown(answer)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })


# =====================================================
# 12. ПЛАНИРОВЩИК
# =====================================================

elif page == "Планировщик":

    st.header("Планировочный помощник")

    st.write(
        "Укажите параметры объекта, чтобы получить "
        "предложение по составу помещений и зонированию."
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
            st.warning("Укажите список необходимых помещений.")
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

Сумма предложенных площадей не должна превышать
заданную общую площадь.
Предусмотри площадь под стены, перегородки
и коммуникации.
Укажи, что площади предварительные
и требуют проверки при проектировании.
"""

            with st.spinner("Подбираю состав помещений..."):
                answer = generate_answer(
                    prompt,
                    max_tokens=1800
                )

                if answer:
                    st.markdown("## Планировочное предложение")
                    st.markdown(answer)


# =====================================================
# 13. ГЕНЕРАТОР АРХИТЕКТУРНЫХ ИДЕЙ
# =====================================================

elif page == "Генератор идей":

    st.header("Генератор архитектурных идей")

    st.write(
        "Создайте концепцию здания, фасада или "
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
            "Опишите функцию здания, целевую аудиторию "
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
Ты опытный архитектор и специалист
по концептуальному проектированию.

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
10. Элементы для архитектурного макета.

Предлагай конкретные решения.
Пиши кратко и без повторов.
"""

        with st.spinner("Разрабатываю архитектурную концепцию..."):
            answer = generate_answer(
                prompt,
                max_tokens=1800
            )

            if answer:
                st.markdown("## Архитектурная концепция")
                st.markdown(answer)


# =====================================================
# 14. БЮДЖЕТ ПРОЕКТА
# =====================================================

elif page == "Бюджет проекта":

    st.header("Расчёт бюджета строительства")

    st.write(
        "Укажите бюджет и параметры здания. "
        "Система рассчитает предварительную стоимость "
        "и подготовит рекомендации."
    )

    budget = st.number_input(
        "Бюджет, ₸",
        min_value=0,
        value=30000000,
        step=1000000,
        key="budget_input"
    )

    building = st.selectbox(
        "Тип здания",
        [
            "Индивидуальный жилой дом",
            "Квартира",
            "Кафе",
            "Общественное здание",
            "Выставочный павильон",
            "Офис",
            "Другое"
        ]
    )

    area = st.number_input(
        "Общая площадь, м²",
        min_value=1.0,
        value=120.0,
        step=5.0
    )

    floors = st.selectbox(
        "Количество этажей",
        [1, 2, 3, 4, 5]
    )

    city = st.text_input(
        "Город строительства",
        value="Алматы"
    )

    construction_rate = st.number_input(
        "Ориентировочная стоимость строительства 1 м², ₸",
        min_value=0,
        value=250000,
        step=10000
    )

    finishing = st.selectbox(
        "Уровень отделки",
        [
            "Черновая отделка",
            "Предчистовая отделка",
            "Чистовая отделка",
            "Премиальная отделка"
        ]
    )

    additional = st.text_area(
        "Дополнительные пожелания",
        placeholder=(
            "Например: гараж, терраса, панорамные окна, "
            "ландшафтный дизайн..."
        )
    )

    reserve_percent = st.slider(
        "Резерв на непредвиденные расходы, %",
        min_value=0,
        max_value=30,
        value=10
    )

    if st.button(
        "Рассчитать бюджет",
        type="primary",
        use_container_width=True
    ):
        if budget <= 0 or construction_rate <= 0:
            st.warning("Укажите бюджет и стоимость строительства за 1 м².")
        else:
            base_cost = area * construction_rate
            reserve = base_cost * reserve_percent / 100
            total_cost = base_cost + reserve
            difference = budget - total_cost

            st.session_state.budget_data = {
                "budget": budget,
                "base_cost": base_cost,
                "reserve": reserve,
                "total_cost": total_cost,
                "difference": difference,
                "area": area,
                "rate": construction_rate,
                "reserve_percent": reserve_percent,
                "building": building,
                "floors": floors,
                "city": city,
                "finishing": finishing,
                "additional": additional
            }

    data = st.session_state.get("budget_data")

    if data:
        st.divider()
        st.subheader("Результаты расчёта")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Бюджет", f"{data['budget']:,.0f} ₸")

        with col2:
            st.metric("Расчётная стоимость", f"{data['total_cost']:,.0f} ₸")

        st.metric("Разница", f"{data['difference']:,.0f} ₸")

        if data["difference"] >= 0:
            st.success(
                "По заданной стоимости за м² бюджет покрывает "
                "расчётную сумму."
            )
        else:
            st.error(
                "Бюджета не хватает на "
                f"{abs(data['difference']):,.0f} ₸."
            )

        st.subheader("Структура расходов")

        breakdown = {
            "Основные строительные работы": 0.45,
            "Фундамент и конструкции": 0.15,
            "Кровля": 0.10,
            "Инженерные системы": 0.15,
            "Отделка": 0.10,
            "Прочие расходы": 0.05
        }

        for name, share in breakdown.items():
            amount = data["base_cost"] * share
            st.write(f"**{name}:** {amount:,.0f} ₸")
            st.progress(share)

        st.write(f"**Резерв:** {data['reserve']:,.0f} ₸")

        st.divider()

        if st.button(
            "Получить рекомендации ИИ",
            use_container_width=True
        ):
            prompt = f"""
Ты консультант по предварительной оценке
стоимости архитектурных проектов.

Проанализируй следующие данные:

Тип объекта: {data['building']}
Город: {data['city']}
Площадь: {data['area']} м²
Этажность: {data['floors']}
Бюджет: {data['budget']} тенге
Заданная стоимость 1 м²: {data['rate']} тенге
Стоимость без резерва: {data['base_cost']} тенге
Резерв: {data['reserve']} тенге
Общая расчётная сумма: {data['total_cost']} тенге
Разница с бюджетом: {data['difference']} тенге
Отделка: {data['finishing']}
Дополнительные пожелания: {data['additional']}

Подготовь рекомендации:

1. Хватает ли бюджета по указанной ставке.
2. Какие статьи расходов требуют внимания.
3. На чём допустимо экономить.
4. Какие решения помогут уложиться в бюджет.
5. Какие расходы часто забывают включить.
6. Какие данные нужны для более точной сметы.

Не выдавай расчёт за рыночную смету.
Не придумывай актуальные цены.
Учитывай, что стоимость 1 м² указал пользователь.
Отдельно укажи, что земля, проектирование,
подключение коммуникаций и благоустройство
не включены в расчёт, если пользователь
не включил их в свою ставку.

Отвечай конкретно и структурированно.
"""

            with st.spinner("ИИ анализирует бюджет..."):
                answer = generate_answer(
                    prompt,
                    max_tokens=1500
                )

                if answer:
                    st.subheader("Рекомендации ИИ")
                    st.markdown(answer)


# =====================================================
# 15. ИНСТРУМЕНТЫ АРХИТЕКТОРА
# =====================================================

elif page == "Инструменты":

    st.header("Инструменты архитектора")

    tool_tabs = st.tabs([
        "Масштаб",
        "Площадь",
        "Единицы измерения"
    ])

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
            st.metric("Реальный размер", f"{real_value / 100:.2f} м")

        with col2:
            st.metric("Реальный размер", f"{real_value:.0f} см")

        st.caption("Формула: размер на чертеже × знаменатель масштаба.")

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

        st.metric("Размер в новом масштабе", f"{converted_length:.2f} см")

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

        st.metric("Площадь прямоугольника", f"{area:.2f} м²")
        st.caption("Формула: длина × ширина.")

    with tool_tabs[2]:
        st.subheader("Перевод единиц измерения")

        unit_value = st.number_input(
            "Значение",
            min_value=0.0,
            value=100.0,
            step=1.0
        )

        unit_type = st.selectbox(
            "Выберите перевод",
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

        st.metric("Результат", f"{conversions[unit_type]:.3f}")


# =====================================================
# 16. АРХИТЕКТУРНЫЙ СПРАВОЧНИК
# =====================================================

elif page == "Справочник":

    st.header("Архитектурный справочник")

    st.write(
        "Краткие объяснения архитектурных терминов "
        "и основных понятий."
    )

    glossary = {
        "Архитектурная композиция": (
            "Организация элементов здания или пространства "
            "в единую художественную систему."
        ),
        "Функциональное зонирование": (
            "Разделение пространства на зоны по их назначению."
        ),
        "Генеральный план": (
            "Чертёж участка с расположением зданий, "
            "проездов, дорожек и благоустройства."
        ),
        "Ситуационный план": (
            "Схема расположения проектируемого объекта "
            "относительно окружающей территории."
        ),
        "Экспликация": (
            "Перечень помещений с их номерами, названиями "
            "и площадями."
        ),
        "Аннотация": (
            "Краткое описание архитектурного проекта, "
            "его назначения и основных решений."
        ),
        "Фасад": (
            "Внешняя сторона здания, изображённая "
            "в ортогональной проекции."
        ),
        "Разрез": (
            "Изображение здания, полученное условным "
            "вертикальным рассечением."
        ),
        "План здания": (
            "Изображение здания в горизонтальном сечении."
        ),
        "Аксонометрия": (
            "Способ изображения объёмного объекта "
            "на плоскости с сохранением трёх измерений."
        ),
        "Несущие конструкции": (
            "Элементы здания, которые воспринимают "
            "и передают нагрузки."
        ),
        "Малые архитектурные формы": (
            "Небольшие объекты благоустройства: скамейки, "
            "навесы, беседки, фонтаны и другие элементы."
        ),
        "Инсоляция": (
            "Облучение помещений и территории прямыми "
            "солнечными лучами."
        ),
        "Эргономика": (
            "Организация пространства с учётом удобства "
            "и потребностей человека."
        ),
        "Масштаб": (
            "Отношение размера изображения к реальному "
            "размеру объекта."
        )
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
        st.markdown(f"- **{scale}**: {description}")


# =====================================================
# 17. ПОДВАЛ
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <div style="color:#0F172A; font-weight:700;">
            PLANWISE AI
        </div>
        <div style="color:#475569; font-size:12px;">
            AI assistant for architectural design
        </div>
        <div style="color:#64748B; font-size:11px; margin-top:8px;">
            ARCHMIND TEAM
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
