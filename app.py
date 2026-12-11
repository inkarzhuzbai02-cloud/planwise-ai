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
IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "imagen-3.0-generate-002"
]


# =====================================================
# 2. ЛОКАЛИЗАЦИЯ (РУССКИЙ / ҚАЗАҚША)
# =====================================================

UI_TEXT = {
    "ru": {
        "kicker": "Architectural Studio · Light Edition",
        "title": "PLANWISE AI",
        "subtitle": "AI-помощник для архитектурного проектирования",
        "lang_label": "Язык / Тіл",
        "lang_names": {"ru": "Русский", "kk": "Қазақша"},
        "ai_lang_rule": "Отвечай строго на русском языке.",
        "missing_key": "Не найден GEMINI_API_KEY. Добавьте ключ в Secrets проекта Streamlit.",
        "quota_error": (
            "Исчерпан лимит запросов к Gemini API (429 RESOURCE_EXHAUSTED). "
            "Проверьте квоту в Google AI Studio, используйте другой ключ или повторите позже."
        ),
        "max_tokens_warn": (
            "Ответ достиг лимита max_output_tokens и мог обрезаться. "
            "Уточните запрос или разбейте задачу на части."
        ),
        "nav": [
            ("analysis", "Анализ плана", "Планировки и чертежи"),
            ("chat", "ИИ-архитектор", "Консультации и разбор"),
            ("planner", "Планировщик", "Зонирование и состав"),
            ("ideas", "Генератор идей", "Концепции и объёмы"),
            ("budget", "Бюджет проекта", "Оценка в тенге"),
            ("tools", "Инструменты", "Масштаб и расчёты"),
            ("glossary", "Справочник", "Термины и масштабы"),
        ],
        "analysis_title": "Анализ архитектурного плана",
        "analysis_desc": (
            "Загрузите чертёж или планировку. Система оценит помещения, "
            "функциональные зоны, связи, недостатки и даст развёрнутые рекомендации."
        ),
        "upload_plan": "Загрузите план (изображение или PDF)",
        "focus_caption": "Быстрый фокус для анализа (подставит текст в требования):",
        "focus_zones": "Фокус: зонирование и проходы",
        "focus_zones_text": (
            "Особое внимание удели разделению приватной и общественной зон, "
            "ширине и логике проходов, связям между помещениями и местам хранения."
        ),
        "focus_light": "Фокус: свет и эргономика",
        "focus_light_text": (
            "Оцени естественное освещение помещений, ориентацию окон, "
            "удобство расстановки мебели и эргономику ключевых узлов."
        ),
        "clear_reqs": "Очистить требования",
        "reqs_label": "Дополнительные требования",
        "reqs_placeholder": (
            "Например: одноэтажный жилой дом, "
            "нужна оценка приватной зоны, проходов и естественного света..."
        ),
        "enhance_label": "Улучшить контраст изображения перед анализом",
        "loaded_plan": "Загруженный чертёж",
        "start_analysis": "Начать анализ",
        "analyzing_spinner": "ИИ анализирует архитектурный план...",
        "json_parse_err": "Не удалось обработать результат",
        "ai_raw_label": "Ответ ИИ",
        "result_title": "Результат анализа",
        "summary_kicker": "Сводка",
        "summary_title": "Общая характеристика",
        "obj_info_title": "Информация об объекте",
        "obj_fields": [
            ("Тип здания", "building_type"),
            ("Общая площадь", "total_area"),
            ("Количество этажей", "floors"),
            ("Описание", "description"),
        ],
        "rooms_title": "Помещения",
        "room_area": "Площадь",
        "room_zone": "Функциональная зона",
        "no_rooms": "Помещения не определены.",
        "connections_title": "Связи между помещениями",
        "no_connections": "Связи не указаны.",
        "problems_title": "Обнаруженные проблемы",
        "priority_kicker": "Приоритет",
        "problem_label": "Проблема",
        "advice_label": "Рекомендация",
        "no_problems": "ИИ не выявил явных проблем по доступной информации.",
        "recs_title": "Рекомендации по улучшению планировки",
        "rec_kicker": "Рекомендация",
        "no_recs": "Рекомендации отсутствуют.",
        "download_report": "Скачать отчёт (.md)",
        "reset_result": "Сбросить результат",
        "chat_title": "Чат с ИИ-архитектором",
        "chat_desc": (
            "Задавайте вопросы по архитектуре, планировкам, "
            "композиции, материалам и проектированию."
        ),
        "clear_chat": "Очистить переписку",
        "quick_q_caption": "Быстрые вопросы для старта:",
        "quick_questions": [
            ("Разбор планировки", "На какие критерии опираться при разборе планировки жилого дома или квартиры?"),
            ("Материалы фасада", "Как подобрать материалы фасада с учётом климата, долговечности и архитектурного стиля?"),
            ("Композиция и макет", "Какие приёмы помогают выстроить выразительную композицию в архитектурном макете?"),
            ("Экспликация и чертёж", "Что должно входить в экспликацию помещений и как грамотно оформить чертёж?"),
        ],
        "chat_thinking": "ИИ готовит ответ...",
        "chat_placeholder": "Напишите свой вопрос...",
        "planner_title": "Планировочный помощник",
        "planner_desc": (
            "Укажите параметры объекта, чтобы получить "
            "предложение по составу помещений и зонированию."
        ),
        "building_type_label": "Тип объекта",
        "planner_buildings": [
            "Индивидуальный жилой дом",
            "Квартира",
            "Общественное здание",
            "Кафе или ресторан",
            "Выставочный павильон",
            "Образовательное здание",
            "Офис",
            "Другое",
        ],
        "total_area_label": "Желаемая общая площадь, м²",
        "floors_label": "Количество этажей",
        "rooms_needed_label": "Какие помещения нужны?",
        "rooms_needed_placeholder": (
            "Например: гостиная, кухня, спальня, "
            "санузел, гардеробная, терраса..."
        ),
        "special_req_label": "Дополнительные пожелания",
        "special_req_placeholder": (
            "Например: панорамные окна, открытая кухня, "
            "отдельный вход, терраса..."
        ),
        "create_plan_btn": "Создать планировочное предложение",
        "need_rooms_warn": "Укажите список необходимых помещений.",
        "planner_spinner": "Подбираю состав помещений...",
        "planner_result_title": "Планировочное предложение",
        "download_plan": "Скачать предложение (.md)",
        "ideas_title": "Генератор архитектурных идей",
        "ideas_desc": (
            "Создайте концепцию здания, фасада или "
            "архитектурного пространства и при необходимости "
            "сгенерируйте визуальный эскиз."
        ),
        "project_type_label": "Тип проекта",
        "idea_types": [
            "Жилой дом",
            "Общественное здание",
            "Выставочный павильон",
            "Кафе",
            "Музей",
            "Образовательное здание",
            "Малые архитектурные формы",
            "Ландшафтный объект",
        ],
        "location_label": "Место расположения",
        "location_placeholder": "Например: Алматы, Казахстан",
        "style_label": "Архитектурный стиль",
        "styles": [
            "Современный",
            "Минимализм",
            "Хай-тек",
            "Бионическая архитектура",
            "Неофутуризм",
            "Эко-архитектура",
            "Деконструктивизм",
            "Национальный современный стиль",
            "Смешанный стиль",
        ],
        "model_accent_btn": "Акцент на макет и объёмную композицию",
        "model_accent_text": (
            "Сделай акцент на выразительной объёмно-пространственной композиции, "
            "членении объёмов, светотени и деталях для физического архитектурного макета."
        ),
        "purpose_label": "Назначение и идея проекта",
        "purpose_placeholder": (
            "Опишите функцию здания, целевую аудиторию "
            "и основную задумку."
        ),
        "gen_idea_btn": "Сгенерировать концепцию",
        "idea_spinner": "Разрабатываю архитектурную концепцию...",
        "idea_result_title": "Архитектурная концепция",
        "gen_sketch_btn": "Сгенерировать эскиз",
        "sketch_spinner": "Создаю визуальный эскиз...",
        "download_idea": "Скачать концепцию (.md)",
        "sketch_title": "Концептуальный визуальный эскиз",
        "sketch_caption": "Предварительный концептуальный эскиз ИИ — носит иллюстративный характер.",
        "budget_title": "Расчёт бюджета строительства",
        "budget_desc": (
            "Укажите бюджет и параметры здания. "
            "Система рассчитает предварительную стоимость "
            "и подготовит рекомендации."
        ),
        "budget_input_label": "Бюджет, ₸",
        "budget_buildings": [
            "Индивидуальный жилой дом",
            "Квартира",
            "Кафе",
            "Общественное здание",
            "Выставочный павильон",
            "Офис",
            "Другое",
        ],
        "area_label": "Общая площадь, м²",
        "city_label": "Город строительства",
        "rate_label": "Ориентировочная стоимость строительства 1 м², ₸",
        "finishing_label": "Уровень отделки",
        "finishings": [
            "Черновая отделка",
            "Предчистовая отделка",
            "Чистовая отделка",
            "Премиальная отделка",
        ],
        "additional_label": "Дополнительные пожелания",
        "additional_placeholder": (
            "Например: гараж, терраса, панорамные окна, "
            "ландшафтный дизайн..."
        ),
        "reserve_label": "Резерв на непредвиденные расходы, %",
        "calc_budget_btn": "Рассчитать бюджет",
        "reset_budget_btn": "Сбросить расчёт",
        "budget_warn": "Укажите бюджет и стоимость строительства за 1 м².",
        "budget_res_title": "Результаты расчёта",
        "metric_budget": "Бюджет",
        "metric_total": "Расчётная стоимость",
        "metric_diff": "Разница",
        "budget_ok": "По заданной стоимости за м² бюджет покрывает расчётную сумму.",
        "budget_short": "Бюджета не хватает на",
        "breakdown_title": "Структура расходов",
        "breakdown_items": [
            ("Основные строительные работы", 0.45),
            ("Фундамент и конструкции", 0.15),
            ("Кровля", 0.10),
            ("Инженерные системы", 0.15),
            ("Отделка", 0.10),
            ("Прочие расходы", 0.05),
        ],
        "reserve_line": "Резерв",
        "ai_budget_btn": "Получить рекомендации ИИ",
        "budget_spinner": "ИИ анализирует бюджет...",
        "ai_budget_title": "Рекомендации ИИ",
        "tools_title": "Инструменты архитектора",
        "tool_tabs": ["Масштаб", "Площадь", "Единицы измерения"],
        "scale_conv_title": "Перевод размеров по масштабу",
        "scale_select": "Масштаб чертежа",
        "drawing_val": "Размер на чертеже, см",
        "real_size": "Реальный размер",
        "scale_formula": "Формула: размер на чертеже × знаменатель масштаба.",
        "scale_to_scale": "Перевод из одного масштаба в другой",
        "source_scale": "Исходный масштаб",
        "target_scale": "Новый масштаб",
        "source_len": "Исходная длина, см",
        "new_scale_size": "Размер в новом масштабе",
        "area_calc_title": "Калькулятор площади",
        "length_m": "Длина, м",
        "width_m": "Ширина, м",
        "rect_area": "Площадь прямоугольника",
        "area_formula": "Формула: длина × ширина.",
        "units_title": "Перевод единиц измерения",
        "unit_val": "Значение",
        "unit_choice": "Выберите перевод",
        "unit_options": [
            "Метры в сантиметры",
            "Сантиметры в метры",
            "Сантиметры в миллиметры",
            "Миллиметры в сантиметры",
            "Метры в миллиметры",
            "Миллиметры в метры",
        ],
        "unit_result": "Результат",
        "glossary_title": "Архитектурный справочник",
        "glossary_desc": "Краткие объяснения архитектурных терминов и основных понятий.",
        "search_term": "Поиск термина",
        "search_placeholder": "Например: фасад, разрез, инсоляция...",
        "popular_scales": "Популярные масштабы",
        "scale_unit_hint": "1 см на чертеже =",
        "footer_sub": "AI assistant for architectural design",
        "default_val": "Не указано",
        "glossary": {
            "Архитектурная композиция": "Организация элементов здания или пространства в единую художественную систему.",
            "Функциональное зонирование": "Разделение пространства на зоны по их назначению.",
            "Генеральный план": "Чертёж участка с расположением зданий, проездов, дорожек и благоустройства.",
            "Ситуационный план": "Схема расположения проектируемого объекта относительно окружающей территории.",
            "Экспликация": "Перечень помещений с их номерами, названиями и площадями.",
            "Аннотация": "Краткое описание архитектурного проекта, его назначения и основных решений.",
            "Фасад": "Внешняя сторона здания, изображённая в ортогональной проекции.",
            "Разрез": "Изображение здания, полученное условным вертикальным рассечением.",
            "План здания": "Изображение здания в горизонтальном сечении.",
            "Аксонометрия": "Способ изображения объёмного объекта на плоскости с сохранением трёх измерений.",
            "Несущие конструкции": "Элементы здания, которые воспринимают и передают нагрузки.",
            "Малые архитектурные формы": "Небольшие объекты благоустройства: скамейки, навесы, беседки, фонтаны и другие элементы.",
            "Инсоляция": "Облучение помещений и территории прямыми солнечными лучами.",
            "Эргономика": "Организация пространства с учётом удобства и потребностей человека.",
            "Масштаб": "Отношение размера изображения к реальному размеру объекта.",
        },
    },
    "kk": {
        "kicker": "Architectural Studio · Light Edition",
        "title": "PLANWISE AI",
        "subtitle": "Сәулеттік жобалауға арналған ЖИ-көмекші",
        "lang_label": "Тіл / Язык",
        "lang_names": {"ru": "Русский", "kk": "Қазақша"},
        "ai_lang_rule": "Жауапты қатаң түрде қазақ тілінде бер.",
        "missing_key": "GEMINI_API_KEY табылмады. Кілт тізімін Streamlit Secrets бөліміне қосыңыз.",
        "quota_error": (
            "Gemini API сұраныс лимиті асты (429 RESOURCE_EXHAUSTED). "
            "Google AI Studio квотасын тексеріңіз, басқа кілт қолданыңыз немесе кейінірек қайталаңыз."
        ),
        "max_tokens_warn": (
            "Жауап max_output_tokens лимитіне жетіп, қысқарып қалуы мүмкін. "
            "Сұранысты нақтылаңыз немесе бөлікке бөліңіз."
        ),
        "nav": [
            ("analysis", "Жоспарды талдау", "Жоспарлар мен сызбалар"),
            ("chat", "ЖИ-сәулетші", "Кеңес және талдау"),
            ("planner", "Жоспарлаушы", "Аймақтау және құрам"),
            ("ideas", "Идеялар генераторы", "Тұжырымдама және пішін"),
            ("budget", "Жоба бюджеті", "Теңгемен бағалау"),
            ("tools", "Құралдар", "Масштаб және есептер"),
            ("glossary", "Анықтамалық", "Терминдер және масштаб"),
        ],
        "analysis_title": "Сәулеттік жоспарды талдау",
        "analysis_desc": (
            "Сызбаны немесе жоспарды жүктеңіз. Жүйе бөлмелерді, "
            "функционалдық аймақтарды, байланыстарды, кемшіліктерді бағалап, кеңейтілген кеңес береді."
        ),
        "upload_plan": "Жоспарды жүктеңіз (сурет немесе PDF)",
        "focus_caption": "Талдау бағытын жылдам таңдау (мәтінді талаптарға қояды):",
        "focus_zones": "Бағыт: аймақтау және өткелдер",
        "focus_zones_text": (
            "Жеке және қоғамдық аймақтардың бөлінуіне, өткелдердің кеңдігі мен логикасына, "
            "бөлмелер байланысына және сақтау орындарына ерекше назар аудар."
        ),
        "focus_light": "Бағыт: жарық және эргономика",
        "focus_light_text": (
            "Бөлмелердің табиғи жарықтануын, терезе бағытын, "
            "жиһаз орналасуын және негізгі түйіндердің эргономикасын бағала."
        ),
        "clear_reqs": "Талаптарды тазарту",
        "reqs_label": "Қосымша талаптар",
        "reqs_placeholder": (
            "Мысалы: бір қабатты тұрғын үй, "
            "жеке аймақты, өткелдерді және табиғи жарықты бағалау керек..."
        ),
        "enhance_label": "Талдау алдында сурет контрастын жақсарту",
        "loaded_plan": "Жүктелген сызба",
        "start_analysis": "Талдауды бастау",
        "analyzing_spinner": "ЖИ сәулеттік жоспарды талдап жатыр...",
        "json_parse_err": "Нәтижені өңдеу мүмкін болмады",
        "ai_raw_label": "ЖИ жауабы",
        "result_title": "Талдау нәтижесі",
        "summary_kicker": "Қорытынды",
        "summary_title": "Жалпы сипаттама",
        "obj_info_title": "Нысан туралы мәлімет",
        "obj_fields": [
            ("Ғимарат түрі", "building_type"),
            ("Жалпы аудан", "total_area"),
            ("Қабат саны", "floors"),
            ("Сипаттама", "description"),
        ],
        "rooms_title": "Бөлмелер",
        "room_area": "Ауданы",
        "room_zone": "Функционалдық аймақ",
        "no_rooms": "Бөлмелер анықталған жоқ.",
        "connections_title": "Бөлмелер арасындағы байланыс",
        "no_connections": "Байланыстар көрсетілмеген.",
        "problems_title": "Анықталған кемшіліктер",
        "priority_kicker": "Деңгейі",
        "problem_label": "Мәселе",
        "advice_label": "Ұсыныс",
        "no_problems": "Қолжетімді дерек бойынша айқын кемшіліктер табылған жоқ.",
        "recs_title": "Жоспарлауды жақсарту ұсыныстары",
        "rec_kicker": "Ұсыныс",
        "no_recs": "Ұсыныстар жоқ.",
        "download_report": "Есепті жүктеу (.md)",
        "reset_result": "Нәтижені тазарту",
        "chat_title": "ЖИ-сәулетшімен чат",
        "chat_desc": (
            "Сәулет, жоспарлау, композиция, "
            "материалдар және жобалау бойынша сұрақ қойыңыз."
        ),
        "clear_chat": "Хат алмасуды тазарту",
        "quick_q_caption": "Бастауға арналған жылдам сұрақтар:",
        "quick_questions": [
            ("Жоспарды талдау", "Тұрғын үй немесе пәтер жоспарын талдағанда қандай критерийлерге сүйену керек?"),
            ("Қасбет материалдары", "Климатты, төзімділікті және сәулет стилін ескере отырып қасбет материалын қалай таңдайды?"),
            ("Композиция және макет", "Сәулеттік макетте айқын композиция құруға қандай тәсілдер көмектеседі?"),
            ("Экспликация және сызба", "Бөлмелер экспликациясына не кіреді және сызбаны қалай дұрыс рәсімдейді?"),
        ],
        "chat_thinking": "ЖИ жауап дайындап жатыр...",
        "chat_placeholder": "Сұрағыңызды жазыңыз...",
        "planner_title": "Жоспарлау көмекшісі",
        "planner_desc": (
            "Бөлмелер құрамы мен аймақтау бойынша ұсыныс алу үшін "
            "нысан параметрлерін көрсетіңіз."
        ),
        "building_type_label": "Нысан түрі",
        "planner_buildings": [
            "Жеке тұрғын үй",
            "Пәтер",
            "Қоғамдық ғимарат",
            "Кафе немесе мейрамхана",
            "Көрме павильоны",
            "Білім беру ғимараты",
            "Кеңсе",
            "Басқа",
        ],
        "total_area_label": "Қажетті жалпы аудан, м²",
        "floors_label": "Қабат саны",
        "rooms_needed_label": "Қандай бөлмелер қажет?",
        "rooms_needed_placeholder": (
            "Мысалы: қонақ бөлме, асүй, жатын бөлме, "
            "санитарлық торап, гардероб, терраса..."
        ),
        "special_req_label": "Қосымша тілектер",
        "special_req_placeholder": (
            "Мысалы: панорамалық терезелер, ашық асүй, "
            "бөлек кіру, терраса..."
        ),
        "create_plan_btn": "Жоспарлау ұсынысын жасау",
        "need_rooms_warn": "Қажетті бөлмелер тізімін көрсетіңіз.",
        "planner_spinner": "Бөлмелер құрамын таңдап жатырмын...",
        "planner_result_title": "Жоспарлау ұсынысы",
        "download_plan": "Ұсынысты жүктеу (.md)",
        "ideas_title": "Сәулеттік идеялар генераторы",
        "ideas_desc": (
            "Ғимараттың, қасбеттің немесе кеңістіктің тұжырымдамасын жасаңыз "
            "және қажет болса көрнекі нобайын салыңыз."
        ),
        "project_type_label": "Жоба түрі",
        "idea_types": [
            "Тұрғын үй",
            "Қоғамдық ғимарат",
            "Көрме павильоны",
            "Кафе",
            "Музей",
            "Білім беру ғимараты",
            "Шағын сәулеттік пішіндер",
            "Ландшафтық нысан",
        ],
        "location_label": "Орналасқан жері",
        "location_placeholder": "Мысалы: Алматы, Қазақстан",
        "style_label": "Сәулет стилі",
        "styles": [
            "Заманауи",
            "Минимализм",
            "Хай-тек",
            "Бионикалық сәулет",
            "Неофутуризм",
            "Эко-сәулет",
            "Деконструктивизм",
            "Заманауи ұлттық стиль",
            "Аралас стиль",
        ],
        "model_accent_btn": "Макет және көлемдік композицияға екпін",
        "model_accent_text": (
            "Көлемдік-кеңістіктік композицияның айқындығына, көлемдердің бөлінуіне, "
            "жарық пен көлеңкеге және физикалық макет бөлшектеріне басымдық бер."
        ),
        "purpose_label": "Жоба мақсаты және идеясы",
        "purpose_placeholder": (
            "Ғимарат қызметін, аудиториясын "
            "және негізгі ойды сипаттаңыз."
        ),
        "gen_idea_btn": "Тұжырымдама жасау",
        "idea_spinner": "Сәулеттік тұжырымдама әзірленіп жатыр...",
        "idea_result_title": "Сәулеттік тұжырымдама",
        "gen_sketch_btn": "Нобай салу",
        "sketch_spinner": "Көрнекі нобай жасалып жатыр...",
        "download_idea": "Тұжырымдаманы жүктеу (.md)",
        "sketch_title": "Тұжырымдамалық көрнекі нобай",
        "sketch_caption": "ЖИ жасаған алдын ала тұжырымдамалық нобай — иллюстрациялық мақсатта.",
        "budget_title": "Құрылыс бюджетін есептеу",
        "budget_desc": (
            "Бюджет пен ғимарат параметрлерін көрсетіңіз. "
            "Жүйе болжамды құнды есептеп, кеңес береді."
        ),
        "budget_input_label": "Бюджет, ₸",
        "budget_buildings": [
            "Жеке тұрғын үй",
            "Пәтер",
            "Кафе",
            "Қоғамдық ғимарат",
            "Көрме павильоны",
            "Кеңсе",
            "Басқа",
        ],
        "area_label": "Жалпы аудан, м²",
        "city_label": "Құрылыс қаласы",
        "rate_label": "1 м² құрылысының болжамды құны, ₸",
        "finishing_label": "Әрлеу деңгейі",
        "finishings": [
            "Қара әрлеу",
            "Тазалауға дайын әрлеу",
            "Таза әрлеу",
            "Премиум әрлеу",
        ],
        "additional_label": "Қосымша тілектер",
        "additional_placeholder": (
            "Мысалы: гараж, терраса, панорамалық терезелер, "
            "ландшафт дизайны..."
        ),
        "reserve_label": "Күтпеген шығындар резерві, %",
        "calc_budget_btn": "Бюджетті есептеу",
        "reset_budget_btn": "Есепті тазарту",
        "budget_warn": "Бюджетті және 1 м² құнын көрсетіңіз.",
        "budget_res_title": "Есептеу нәтижелері",
        "metric_budget": "Бюджет",
        "metric_total": "Есептелген құн",
        "metric_diff": "Айырмасы",
        "budget_ok": "Көрсетілген 1 м² құны бойынша бюджет есептелген соманы жабады.",
        "budget_short": "Бюджет мына сомаға жетпейді:",
        "breakdown_title": "Шығындар құрылымы",
        "breakdown_items": [
            ("Негізгі құрылыс жұмыстары", 0.45),
            ("Іргетас және конструкциялар", 0.15),
            ("Шатыр", 0.10),
            ("Инженерлік жүйелер", 0.15),
            ("Әрлеу жұмыстары", 0.10),
            ("Өзге шығындар", 0.05),
        ],
        "reserve_line": "Резерв",
        "ai_budget_btn": "ЖИ кеңесін алу",
        "budget_spinner": "ЖИ бюджетті талдап жатыр...",
        "ai_budget_title": "ЖИ кеңестері",
        "tools_title": "Сәулетші құралдары",
        "tool_tabs": ["Масштаб", "Аудан", "Өлшем бірліктері"],
        "scale_conv_title": "Масштаб бойынша өлшем ауыстыру",
        "scale_select": "Сызба масштабы",
        "drawing_val": "Сызбадағы өлшем, см",
        "real_size": "Нақты өлшем",
        "scale_formula": "Формула: сызбадағы өлшем × масштаб бөлгіші.",
        "scale_to_scale": "Бір масштабтан екінші масштабқа ауыстыру",
        "source_scale": "Бастапқы масштаб",
        "target_scale": "Жаңа масштаб",
        "source_len": "Бастапқы ұзындық, см",
        "new_scale_size": "Жаңа масштабтағы өлшем",
        "area_calc_title": "Аудан калькуляторы",
        "length_m": "Ұзындығы, м",
        "width_m": "Ені, м",
        "rect_area": "Тіктөртбұрыш ауданы",
        "area_formula": "Формула: ұзындығы × ені.",
        "units_title": "Өлшем бірліктерін түрлендіру",
        "unit_val": "Мәні",
        "unit_choice": "Аудару түрін таңдаңыз",
        "unit_options": [
            "Метрден сантиметрге",
            "Сантиметрден метрге",
            "Сантиметрден миллиметрге",
            "Миллиметрден сантиметрге",
            "Метрден миллиметрге",
            "Миллиметрден метрге",
        ],
        "unit_result": "Нәтиже",
        "glossary_title": "Сәулет анықтамалығы",
        "glossary_desc": "Сәулет терминдері мен негізгі ұғымдардың қысқаша түсіндірмесі.",
        "search_term": "Термин іздеу",
        "search_placeholder": "Мысалы: қасбет, қима, инсоляция...",
        "popular_scales": "Жиі қолданылатын масштабтар",
        "scale_unit_hint": "Сызбадағы 1 см =",
        "footer_sub": "AI assistant for architectural design",
        "default_val": "Көрсетілмеген",
        "glossary": {
            "Сәулет композициясы": "Ғимарат немесе кеңістік элементтерін біртұтас көркем жүйеге біріктіру.",
            "Функционалдық аймақтау": "Кеңістікті мақсатына қарай аймақтарға бөлу.",
            "Бас жоспар": "Ғимараттардың, өткелдердің, жолдардың және абаттандырудың орналасу сызбасы.",
            "Ахуалдық жоспар": "Жобаланатын нысанның қоршаған ортаға қатысты орналасу сұлбасы.",
            "Экспликация": "Бөлмелердің нөмірі, атауы және ауданы көрсетілген тізбе.",
            "Аннотация": "Сәулет жобасының, оның мақсаты мен негізгі шешімдерінің қысқаша сипаттамасы.",
            "Қасбет": "Ортогональды проекцияда бейнеленген ғимараттың сыртқы жағы.",
            "Қима": "Шартты тік қию арқылы алынған ғимарат бейнесі.",
            "Ғимарат жоспары": "Көлденең қимадағы ғимарат бейнесі.",
            "Аксонометрия": "Көлемді нысанды үш өлшемін сақтай отырып жазықтықта бейнелеу тәсілі.",
            "Көтергіш конструкциялар": "Жүктемелерді қабылдайтын және беретін ғимарат элементтері.",
            "Шағын сәулеттік пішіндер": "Абаттандырудың шағын нысандары: орындықтар, қалқалар, күркелер, субұрқақтар және т.б.",
            "Инсоляция": "Бөлмелер мен аумақтың тікелей күн сәулесімен жарықтануы.",
            "Эргономика": "Адамның ыңғайы мен қажеттіліктерін ескере отырып кеңістікті ұйымдастыру.",
            "Масштаб": "Бейне өлшемінің нысанның нақты өлшеміне қатынасы.",
        },
    },
}


def get_lang():
    if "lang" not in st.session_state:
        st.session_state.lang = "ru"
    return st.session_state.lang


def tr(key):
    lang = get_lang()
    pack = UI_TEXT.get(lang, UI_TEXT["ru"])
    return pack.get(key, UI_TEXT["ru"].get(key, key))


# =====================================================
# 3. СВЕТЛАЯ ТЕМА И КОНТРАСТ ЭЛЕМЕНТОВ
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
    max-width: 1120px;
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

div[data-testid="stChatInput"] {
    left: 0 !important;
    right: 0 !important;
    margin: 0 auto !important;
    max-width: 1120px !important;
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

.studio-header {
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 12px;
    margin-bottom: 16px;
}

.studio-kicker {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #0F766E;
    background-color: #F0FDFA;
    border: 1px solid #CCFBF1;
    padding: 3px 9px;
    border-radius: 6px;
    margin-bottom: 6px;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    margin: 0;
}

.subtitle {
    color: #64748B;
    font-size: 14px;
    margin-top: 4px;
    margin-bottom: 0;
}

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

div.stButton > button {
    width: 100%;
    min-height: 42px;
    height: auto;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid #CBD5E1;
    background-color: #FFFFFF;
    color: #0F172A;
    -webkit-text-fill-color: #0F172A;
    font-weight: 600;
    font-size: 13px;
    line-height: 1.25;
    transition: all 0.15s ease;
}

div.stButton > button:hover {
    background-color: #F1F5F9;
    border-color: #0F766E;
    color: #0F766E;
    -webkit-text-fill-color: #0F766E;
}

div.stButton > button[kind="primary"] {
    background-color: #0F766E;
    border-color: #0F766E;
    color: #FFFFFF;
    -webkit-text-fill-color: #FFFFFF;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #115E59;
    border-color: #115E59;
    color: #FFFFFF;
    -webkit-text-fill-color: #FFFFFF;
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
# 4. GEMINI API (ТЕКСТ И ИЗОБРАЖЕНИЯ)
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


def _build_config(max_tokens, thinking_level):
    safe_max_tokens = min(max(int(max_tokens), 256), 65536)
    if thinking_level:
        try:
            return types.GenerateContentConfig(
                max_output_tokens=safe_max_tokens,
                thinking_config=types.ThinkingConfig(
                    thinking_level=thinking_level
                )
            )
        except Exception:
            pass
    return types.GenerateContentConfig(
        max_output_tokens=safe_max_tokens
    )


def generate_answer(prompt, image=None, max_tokens=8192, thinking_level="MEDIUM"):
    api_key = get_api_key()
    if not api_key:
        st.error(tr("missing_key"))
        return None

    full_prompt = f"{prompt}\n\n{tr('ai_lang_rule')}"

    try:
        client = get_client(api_key)
        config = _build_config(max_tokens, thinking_level)

        contents = [full_prompt]
        if image is not None:
            contents.append(
                types.Part.from_bytes(
                    data=image,
                    mime_type="image/jpeg"
                )
            )

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config
        )

        if response.candidates:
            finish_reason = str(
                getattr(response.candidates[0], "finish_reason", "")
            )
            if "MAX_TOKENS" in finish_reason:
                st.warning(tr("max_tokens_warn"))

        return response.text

    except Exception as error:
        err_str = str(error)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            st.error(tr("quota_error"))
        else:
            st.error(f"Ошибка Gemini API: {error}")
        return None


def generate_concept_image(prompt):
    api_key = get_api_key()
    if not api_key:
        st.error(tr("missing_key"))
        return None

    try:
        client = get_client(api_key)

        for img_model in IMAGE_MODELS:
            try:
                if img_model.startswith("imagen-"):
                    result = client.models.generate_images(
                        model=img_model,
                        prompt=prompt,
                        config=types.GenerateImagesConfig(
                            number_of_images=1,
                            aspect_ratio="16:9"
                        )
                    )
                    if result.generated_images:
                        img_bytes = result.generated_images[0].image.image_bytes
                        return Image.open(io.BytesIO(img_bytes))
                else:
                    response = client.models.generate_content(
                        model=img_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_modalities=["IMAGE"]
                        )
                    )
                    if response.candidates:
                        for part in response.candidates[0].content.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                return Image.open(io.BytesIO(inline.data))
            except Exception:
                continue

        st.warning(
            "Не удалось сгенерировать изображение / Нобай жасалмады. "
            "Проверьте доступ к модели генерации изображений."
        )
        return None

    except Exception as error:
        err_str = str(error)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
            st.error(tr("quota_error"))
        else:
            st.error(f"Ошибка при генерации изображения: {error}")
        return None


# =====================================================
# 5. ОБРАБОТКА ИЗОБРАЖЕНИЙ
# =====================================================

def load_image(uploaded_file):
    try:
        file_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name.lower()

        if filename.endswith(".pdf"):
            document = fitz.open(stream=file_bytes, filetype="pdf")
            if len(document) == 0:
                raise ValueError("PDF-файл пустой.")
            page = document.load_page(0)
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        else:
            image = Image.open(io.BytesIO(file_bytes)).convert("RGB")

        image.thumbnail((1200, 1200))
        return image

    except Exception as error:
        st.error(f"Не удалось открыть файл: {error}")
        return None


def image_to_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80, optimize=True)
    return buffer.getvalue()


def enhance(image):
    try:
        img_array = np.array(image)
        lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        improved_l = clahe.apply(l_channel)
        merged = cv2.merge([improved_l, a_channel, b_channel])
        result = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        return Image.fromarray(result)
    except Exception:
        return image


@st.cache_data(show_spinner=False)
def enhance_cached(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    result = enhance(image)
    return image_to_bytes(result)


# =====================================================
# 6. ОБРАБОТКА JSON И ОТЧЁТОВ
# =====================================================

def extract_json(text):
    if not text:
        raise ValueError("ИИ вернул пустой ответ.")

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```[\s\S]*$", "", cleaned).strip()

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("В ответе ИИ не найден JSON.")

    candidate = cleaned[start:]
    end = candidate.rfind("}")

    if end != -1:
        try:
            return json.loads(candidate[:end + 1])
        except json.JSONDecodeError:
            pass

    repaired = candidate
    if repaired.count('"') % 2 != 0:
        repaired += '"'

    open_brackets = repaired.count("[") - repaired.count("]")
    open_braces = repaired.count("{") - repaired.count("}")

    if open_brackets > 0:
        repaired += "]" * open_brackets
    if open_braces > 0:
        repaired += "}" * open_braces

    try:
        return json.loads(repaired)
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON error: {error}")


def safe_list(value):
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def safe_text(value, default=None):
    if default is None:
        default = tr("default_val")
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def safe_html(value, default=None):
    return html.escape(safe_text(value, default))


PLAN_PROMPT = """
Ты опытный архитектор-консультант. Проанализируй загруженный архитектурный план.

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

Правила точности:
- Не выдумывай размеры и площади. Если информация не читается, прямо укажи это.
- Не утверждай, что выполнил проверку строительных нормативов или СНиП/СП.
- Не выдавай предположения за точные измерения.

Правила для рекомендаций (recommendations):
- Каждая рекомендация должна быть развёрнутой (2–3 содержательных предложения) и иметь практический архитектурный смысл.
- Объясняй: что именно стоит улучшить, почему это важно для удобства/зонирования/светотени/логистики и какой проектный вариант рассмотреть.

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
            "advice": "Развёрнутая практическая рекомендация по устранению"
        }
    ],
    "recommendations": [
        "Развёрнутая содержательная рекомендация (2–3 предложения с объяснением зачем и как)"
    ]
}

Ограничения:
- Не более 12 помещений.
- Не более 5 проблем.
- От 3 до 6 развёрнутых рекомендаций.
- Ответ должен содержать только валидный JSON без лишнего текста до и после.
"""


def to_md(result):
    lines = ["# PLANWISE AI", ""]
    lines.append(f"## {tr('summary_title')}")
    lines.append(safe_text(result.get("summary")))
    lines.append("")

    apartment = result.get("apartment", {})
    if isinstance(apartment, dict):
        lines.append(f"## {tr('obj_info_title')}")
        for key, value in apartment.items():
            lines.append(f"- **{key}:** {safe_text(value)}")
        lines.append("")

    lines.append(f"## {tr('rooms_title')}")
    for room in safe_list(result.get("rooms")):
        if isinstance(room, dict):
            lines.append(f"- **{safe_text(room.get('name'))}**")
            lines.append(f"  - {tr('room_area')}: {safe_text(room.get('area'))}")
            lines.append(f"  - {tr('room_zone')}: {safe_text(room.get('zone'))}")
            lines.append(f"  - {safe_text(room.get('description'))}")

    lines.append("")
    lines.append(f"## {tr('connections_title')}")
    for connection in safe_list(result.get("connections")):
        lines.append(f"- {safe_text(connection)}")

    lines.append("")
    lines.append(f"## {tr('problems_title')}")
    for problem in safe_list(result.get("problems")):
        if isinstance(problem, dict):
            lines.append(f"- **{safe_text(problem.get('severity'))}:** {safe_text(problem.get('issue'))}")
            lines.append(f"  - {safe_text(problem.get('advice'))}")
        else:
            lines.append(f"- {safe_text(problem)}")

    lines.append("")
    lines.append(f"## {tr('recs_title')}")
    for recommendation in safe_list(result.get("recommendations")):
        lines.append(f"- {safe_text(recommendation)}")

    return "\n".join(lines)


def make_text_md(title, subtitle, body):
    return f"# PLANWISE AI\n## {title}\n*{subtitle}*\n\n{body}\n"


def show_analysis(result):
    st.markdown(f"## {html.escape(tr('result_title'))}")

    st.markdown(
        f"""
        <div class="section-card section-card-accent">
            <div class="small-muted">{html.escape(tr('summary_kicker'))}</div>
            <div class="card-title">{html.escape(tr('summary_title'))}</div>
            <p style="margin-bottom:0;">{safe_html(result.get("summary"))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    apartment = result.get("apartment", {})
    if isinstance(apartment, dict):
        st.subheader(tr("obj_info_title"))
        fields = tr("obj_fields")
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

    st.subheader(tr("rooms_title"))
    rooms = safe_list(result.get("rooms"))
    if rooms:
        for index, room in enumerate(rooms, 1):
            if not isinstance(room, dict):
                continue
            st.markdown(
                f"""
                <div class="section-card">
                    <div class="card-title">{index}. {safe_html(room.get("name"))}</div>
                    <p style="margin-bottom:4px;"><b>{html.escape(tr('room_area'))}:</b> {safe_html(room.get("area"))}</p>
                    <p style="margin-bottom:4px;"><b>{html.escape(tr('room_zone'))}:</b> {safe_html(room.get("zone"))}</p>
                    <p style="margin-bottom:0;">{safe_html(room.get("description"))}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info(tr("no_rooms"))

    st.subheader(tr("connections_title"))
    connections = safe_list(result.get("connections"))
    if connections:
        for connection in connections:
            st.markdown(f"- {safe_text(connection)}")
    else:
        st.info(tr("no_connections"))

    st.subheader(tr("problems_title"))
    problems = safe_list(result.get("problems"))
    if problems:
        for index, problem in enumerate(problems, 1):
            if isinstance(problem, dict):
                st.markdown(
                    f"""
                    <div class="section-card">
                        <div class="small-muted">{html.escape(tr('priority_kicker'))}</div>
                        <div class="card-title">{index}. {safe_html(problem.get("severity"))}</div>
                        <p style="margin-bottom:6px;"><b>{html.escape(tr('problem_label'))}:</b> {safe_html(problem.get("issue"))}</p>
                        <p style="margin-bottom:0;"><b>{html.escape(tr('advice_label'))}:</b> {safe_html(problem.get("advice"))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(f"- {safe_text(problem)}")
    else:
        st.success(tr("no_problems"))

    st.subheader(tr("recs_title"))
    recommendations = safe_list(result.get("recommendations"))
    if recommendations:
        for index, recommendation in enumerate(recommendations, 1):
            st.markdown(
                f"""
                <div class="section-card section-card-accent">
                    <div class="small-muted">{html.escape(tr('rec_kicker'))} {index}</div>
                    <p style="margin-bottom:0; line-height:1.55;">{safe_html(recommendation)}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info(tr("no_recs"))

    st.divider()
    col_dl, col_clr = st.columns([3, 1])

    with col_dl:
        st.download_button(
            label=tr("download_report"),
            data=to_md(result).encode("utf-8"),
            file_name="planwise_report.md",
            mime="text/markdown",
            use_container_width=True
        )

    with col_clr:
        if st.button(tr("reset_result"), use_container_width=True):
            st.session_state.pop("plan_result", None)
            st.rerun()


# =====================================================
# 7. ШАПКА, ЯЗЫК И НАВИГАЦИЯ (2 РЯДА: 4 + 3)
# =====================================================

lang = get_lang()
lang_options = ["ru", "kk"]

hdr_left, hdr_right = st.columns([4, 1.3])

with hdr_left:
    st.markdown(
        f"""
        <div class="studio-header">
            <div class="studio-kicker">{html.escape(tr("kicker"))}</div>
            <div class="main-title">{html.escape(tr("title"))}</div>
            <p class="subtitle">{html.escape(tr("subtitle"))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with hdr_right:
    selected_lang = st.selectbox(
        tr("lang_label"),
        options=lang_options,
        index=lang_options.index(lang),
        format_func=lambda code: UI_TEXT[lang]["lang_names"][code],
        key="site_lang_selector"
    )
    if selected_lang != lang:
        st.session_state.lang = selected_lang
        st.rerun()

nav_items = tr("nav")

if "current_page_key" not in st.session_state:
    st.session_state.current_page_key = "analysis"

columns = st.columns(4)

for index, (page_key, page_name, hint) in enumerate(nav_items):
    if index == 4:
        columns = st.columns(3)

    column_index = index if index < 4 else index - 4

    with columns[column_index]:
        is_active = st.session_state.current_page_key == page_key
        if st.button(
            page_name,
            key=f"nav_{index}",
            type="primary" if is_active else "secondary",
            use_container_width=True
        ):
            st.session_state.current_page_key = page_key
            st.rerun()

        st.markdown(
            f'<div class="small-muted" style="text-align:center; margin-top:4px; margin-bottom:10px;">{html.escape(hint)}</div>',
            unsafe_allow_html=True
        )

page = st.session_state.current_page_key
st.divider()


# =====================================================
# 8. РАЗДЕЛЫ ПРИЛОЖЕНИЯ
# =====================================================

if page == "analysis":
    st.header(tr("analysis_title"))
    st.write(tr("analysis_desc"))

    uploaded_file = st.file_uploader(
        tr("upload_plan"),
        type=["jpg", "jpeg", "png", "pdf"],
        key="plan_upload"
    )

    if "plan_requirements" not in st.session_state:
        st.session_state.plan_requirements = ""

    st.caption(tr("focus_caption"))
    f_col1, f_col2, f_col3 = st.columns(3)

    with f_col1:
        if st.button(tr("focus_zones"), key="focus_zones"):
            st.session_state.plan_requirements = tr("focus_zones_text")
            st.rerun()

    with f_col2:
        if st.button(tr("focus_light"), key="focus_light"):
            st.session_state.plan_requirements = tr("focus_light_text")
            st.rerun()

    with f_col3:
        if st.button(tr("clear_reqs"), key="focus_clear"):
            st.session_state.plan_requirements = ""
            st.rerun()

    requirements = st.text_area(
        tr("reqs_label"),
        key="plan_requirements",
        placeholder=tr("reqs_placeholder"),
        height=100
    )

    improve_image = st.checkbox(tr("enhance_label"), value=True)

    if uploaded_file:
        image = load_image(uploaded_file)
        if image is not None:
            st.subheader(tr("loaded_plan"))
            st.image(image, use_container_width=True)

            if st.button(tr("start_analysis"), type="primary", use_container_width=True):
                with st.spinner(tr("analyzing_spinner")):
                    original_bytes = image_to_bytes(image)
                    image_bytes = enhance_cached(original_bytes) if improve_image else original_bytes

                    prompt = (
                        PLAN_PROMPT
                        + "\n\nДополнительные требования пользователя:\n"
                        + (requirements if requirements.strip() else "Не указаны.")
                    )

                    answer = generate_answer(
                        prompt,
                        image_bytes,
                        max_tokens=12000,
                        thinking_level="HIGH"
                    )

                    if answer:
                        try:
                            st.session_state.plan_result = extract_json(answer)
                        except Exception as error:
                            st.error(f"{tr('json_parse_err')}: {error}")
                            st.text_area(tr("ai_raw_label"), answer, height=300)

    if st.session_state.get("plan_result"):
        st.divider()
        show_analysis(st.session_state.plan_result)


elif page == "chat":
    st.header(tr("chat_title"))
    st.write(tr("chat_desc"))

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if st.button(tr("clear_chat"), use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption(tr("quick_q_caption"))
    quick_questions = tr("quick_questions")
    q_cols = st.columns(4)
    for idx, (q_label, q_text) in enumerate(quick_questions):
        with q_cols[idx]:
            if st.button(q_label, key=f"quick_q_{idx}"):
                st.session_state.chat_history.append({"role": "user", "content": q_text})
                st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if (
        st.session_state.chat_history
        and st.session_state.chat_history[-1]["role"] == "user"
    ):
        conversation = []
        for message in st.session_state.chat_history[-6:]:
            role = "User" if message["role"] == "user" else "Assistant"
            conversation.append(f"{role}: {message['content']}")

        chat_prompt = (
            "Ты профессиональный ИИ-архитектор и консультант для студентов и начинающих архитекторов. "
            "Отвечай понятно, структурированно, без выдуманных нормативов.\n\n"
            + "\n\n".join(conversation)
        )

        with st.chat_message("assistant"):
            with st.spinner(tr("chat_thinking")):
                answer = generate_answer(chat_prompt, max_tokens=3000, thinking_level="MEDIUM")
                if answer:
                    st.markdown(answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})

    user_message = st.chat_input(tr("chat_placeholder"))
    if user_message:
        st.session_state.chat_history.append({"role": "user", "content": user_message})
        st.rerun()


elif page == "planner":
    st.header(tr("planner_title"))
    st.write(tr("planner_desc"))

    building_type = st.selectbox(tr("building_type_label"), tr("planner_buildings"))
    total_area = st.number_input(tr("total_area_label"), min_value=10.0, max_value=10000.0, value=120.0, step=5.0)
    floors = st.selectbox(tr("floors_label"), [1, 2, 3, 4, 5, 6, 7, 8])
    rooms_input = st.text_area(tr("rooms_needed_label"), placeholder=tr("rooms_needed_placeholder"), height=110)
    special_requirements = st.text_area(tr("special_req_label"), placeholder=tr("special_req_placeholder"), height=90)

    if st.button(tr("create_plan_btn"), type="primary", use_container_width=True):
        if not rooms_input.strip():
            st.warning(tr("need_rooms_warn"))
        else:
            prompt = f"""
Ты архитектор-проектировщик. Составь предварительное планировочное предложение.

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
6. Подробные рекомендации по планировке с обоснованием.

Сумма предложенных площадей не должна превышать заданную общую площадь, учитывай стены и коммуникации. Укажи, что площади предварительные.
"""
            with st.spinner(tr("planner_spinner")):
                answer = generate_answer(prompt, max_tokens=6000, thinking_level="MEDIUM")
                if answer:
                    st.session_state.planner_result = answer

    if st.session_state.get("planner_result"):
        st.markdown(f"## {html.escape(tr('planner_result_title'))}")
        st.markdown(st.session_state.planner_result)

        md_doc = make_text_md(
            tr("planner_result_title"),
            f"{building_type} · {total_area} m² · {floors}",
            st.session_state.planner_result
        )
        st.download_button(
            label=tr("download_plan"),
            data=md_doc.encode("utf-8"),
            file_name="planwise_planner.md",
            mime="text/markdown",
            use_container_width=True
        )


elif page == "ideas":
    st.header(tr("ideas_title"))
    st.write(tr("ideas_desc"))

    project_type = st.selectbox(tr("project_type_label"), tr("idea_types"))
    project_location = st.text_input(tr("location_label"), placeholder=tr("location_placeholder"))
    style = st.selectbox(tr("style_label"), tr("styles"))

    if "idea_purpose" not in st.session_state:
        st.session_state.idea_purpose = ""

    if st.button(tr("model_accent_btn"), key="idea_model_btn"):
        st.session_state.idea_purpose = tr("model_accent_text")
        st.rerun()

    project_purpose = st.text_area(
        tr("purpose_label"),
        key="idea_purpose",
        placeholder=tr("purpose_placeholder"),
        height=100
    )

    if st.button(tr("gen_idea_btn"), type="primary", use_container_width=True):
        prompt = f"""
Ты опытный архитектор и специалист по концептуальному проектированию. Разработай архитектурную концепцию.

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
"""
        with st.spinner(tr("idea_spinner")):
            answer = generate_answer(prompt, max_tokens=6000, thinking_level="MEDIUM")
            if answer:
                st.session_state.idea_result = answer
                st.session_state.pop("idea_image", None)

    if st.session_state.get("idea_result"):
        st.markdown(f"## {html.escape(tr('idea_result_title'))}")
        st.markdown(st.session_state.idea_result)

        btn_img, btn_dl = st.columns(2)

        with btn_img:
            if st.button(tr("gen_sketch_btn"), use_container_width=True):
                visual_prompt = (
                    f"Architectural concept sketch and clean exterior/spatial visualization. "
                    f"Project type: {project_type}. Architectural style: {style}. "
                    f"Location context: {project_location or 'natural daylight environment'}. "
                    f"Concept details: {project_purpose or st.session_state.idea_result[:500]}. "
                    f"Clear architectural proportions, realistic materials, natural lighting, no text."
                )
                with st.spinner(tr("sketch_spinner")):
                    concept_img = generate_concept_image(visual_prompt)
                    if concept_img is not None:
                        st.session_state.idea_image = concept_img

        with btn_dl:
            md_doc = make_text_md(
                tr("idea_result_title"),
                f"{project_type} · {style} · {project_location or tr('default_val')}",
                st.session_state.idea_result
            )
            st.download_button(
                label=tr("download_idea"),
                data=md_doc.encode("utf-8"),
                file_name="planwise_concept.md",
                mime="text/markdown",
                use_container_width=True
            )

        if st.session_state.get("idea_image") is not None:
            st.subheader(tr("sketch_title"))
            st.image(st.session_state.idea_image, use_container_width=True)
            st.caption(tr("sketch_caption"))


elif page == "budget":
    st.header(tr("budget_title"))
    st.write(tr("budget_desc"))

    budget = st.number_input(tr("budget_input_label"), min_value=0, value=30000000, step=1000000, key="budget_input")
    building = st.selectbox(tr("building_type_label"), tr("budget_buildings"))
    area = st.number_input(tr("area_label"), min_value=1.0, value=120.0, step=5.0)
    floors = st.selectbox(tr("floors_label"), [1, 2, 3, 4, 5])
    city = st.text_input(tr("city_label"), value="Алматы")
    construction_rate = st.number_input(tr("rate_label"), min_value=0, value=250000, step=10000)
    finishing = st.selectbox(tr("finishing_label"), tr("finishings"))
    additional = st.text_area(tr("additional_label"), placeholder=tr("additional_placeholder"))
    reserve_percent = st.slider(tr("reserve_label"), min_value=0, max_value=30, value=10)

    b_col1, b_col2 = st.columns([3, 1])
    with b_col1:
        calc_clicked = st.button(tr("calc_budget_btn"), type="primary", use_container_width=True)
    with b_col2:
        if st.button(tr("reset_budget_btn"), use_container_width=True):
            st.session_state.pop("budget_data", None)
            st.rerun()

    if calc_clicked:
        if budget <= 0 or construction_rate <= 0:
            st.warning(tr("budget_warn"))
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
                "additional": additional,
            }

    data = st.session_state.get("budget_data")
    if data:
        st.divider()
        st.subheader(tr("budget_res_title"))

        col1, col2 = st.columns(2)
        with col1:
            st.metric(tr("metric_budget"), f"{data['budget']:,.0f} ₸")
        with col2:
            st.metric(tr("metric_total"), f"{data['total_cost']:,.0f} ₸")

        st.metric(tr("metric_diff"), f"{data['difference']:,.0f} ₸")

        if data["difference"] >= 0:
            st.success(tr("budget_ok"))
        else:
            st.error(f"{tr('budget_short')} {abs(data['difference']):,.0f} ₸.")

        st.subheader(tr("breakdown_title"))
        for name, share in tr("breakdown_items"):
            amount = data["base_cost"] * share
            st.write(f"**{name}:** {amount:,.0f} ₸")
            st.progress(share)

        st.write(f"**{tr('reserve_line')}:** {data['reserve']:,.0f} ₸")
        st.divider()

        if st.button(tr("ai_budget_btn"), use_container_width=True):
            prompt = f"""
Ты консультант по предварительной оценке стоимости архитектурных проектов.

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

Дай развёрнутые рекомендации: запас/дефицит, статьи расходов, точки экономии, проектные решения, упущенные расходы и какие данные нужны для точной сметы. Не выдавай расчёт за рыночную смету и укажи, что земля, проектирование, коммуникации и благоустройство не включены, если не заложены в ставку.
"""
            with st.spinner(tr("budget_spinner")):
                answer = generate_answer(prompt, max_tokens=4500, thinking_level="MEDIUM")
                if answer:
                    st.subheader(tr("ai_budget_title"))
                    st.markdown(answer)


elif page == "tools":
    st.header(tr("tools_title"))
    tool_tabs = st.tabs(tr("tool_tabs"))

    scale_options = {
        "1:50": 50,
        "1:100": 100,
        "1:125": 125,
        "1:200": 200,
        "1:250": 250,
        "1:500": 500,
        "1:1000": 1000,
    }

    with tool_tabs[0]:
        st.subheader(tr("scale_conv_title"))
        scale_name = st.selectbox(tr("scale_select"), list(scale_options.keys()))
        drawing_value = st.number_input(tr("drawing_val"), min_value=0.0, value=5.0, step=0.1)

        real_value = drawing_value * scale_options[scale_name]
        c1, c2 = st.columns(2)
        with c1:
            st.metric(tr("real_size"), f"{real_value / 100:.2f} м")
        with c2:
            st.metric(tr("real_size"), f"{real_value:.0f} см")
        st.caption(tr("scale_formula"))

        st.divider()
        st.subheader(tr("scale_to_scale"))
        source_scale = st.selectbox(tr("source_scale"), list(scale_options.keys()), index=2)
        target_scale = st.selectbox(tr("target_scale"), list(scale_options.keys()), index=1)
        source_length = st.number_input(tr("source_len"), min_value=0.0, value=5.0, step=0.1)

        converted_length = source_length * scale_options[source_scale] / scale_options[target_scale]
        st.metric(tr("new_scale_size"), f"{converted_length:.2f} см")

    with tool_tabs[1]:
        st.subheader(tr("area_calc_title"))
        length = st.number_input(tr("length_m"), min_value=0.0, value=5.0, step=0.1, key="area_length")
        width = st.number_input(tr("width_m"), min_value=0.0, value=4.0, step=0.1, key="area_width")
        st.metric(tr("rect_area"), f"{length * width:.2f} м²")
        st.caption(tr("area_formula"))

    with tool_tabs[2]:
        st.subheader(tr("units_title"))
        unit_value = st.number_input(tr("unit_val"), min_value=0.0, value=100.0, step=1.0)
        opts = tr("unit_options")
        unit_type = st.selectbox(tr("unit_choice"), opts)

        vals = [
            unit_value * 100,
            unit_value / 100,
            unit_value * 10,
            unit_value / 10,
            unit_value * 1000,
            unit_value / 1000,
        ]
        res_map = dict(zip(opts, vals))
        st.metric(tr("unit_result"), f"{res_map[unit_type]:.3f}")


elif page == "glossary":
    st.header(tr("glossary_title"))
    st.write(tr("glossary_desc"))

    glossary_dict = tr("glossary")
    search_term = st.text_input(tr("search_term"), placeholder=tr("search_placeholder"))

    for term, definition in glossary_dict.items():
        if (
            not search_term
            or search_term.lower() in term.lower()
            or search_term.lower() in definition.lower()
        ):
            with st.expander(term):
                st.write(definition)

    st.divider()
    st.subheader(tr("popular_scales"))

    scale_data = [
        ("1:50", "0,5 м"),
        ("1:100", "1 м"),
        ("1:125", "1,25 м"),
        ("1:200", "2 м"),
        ("1:500", "5 м"),
        ("1:1000", "10 м"),
    ]
    for scale, real_m in scale_data:
        st.markdown(f"- **{scale}**: {tr('scale_unit_hint')} {real_m}")


# =====================================================
# 9. ПОДВАЛ
# =====================================================

st.divider()

st.markdown(
    f"""
    <div style="text-align:center; padding:12px;">
        <div style="color:#0F172A; font-weight:700;">
            {html.escape(tr("title"))}
        </div>
        <div style="color:#475569; font-size:12px;">
            {html.escape(tr("footer_sub"))}
        </div>
        <div style="color:#64748B; font-size:11px; margin-top:8px;">
            ARCHMIND TEAM
        </div>
    </div>
    """,
    unsafe_allow_html=True
)
