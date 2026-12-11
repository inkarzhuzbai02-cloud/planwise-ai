import html
import io
import json
import math
import os
import random
import re
from datetime import date

import cv2
import fitz
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

st.set_page_config(
    page_title="PLANWISE AI",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL = "gemini-3.6-flash"
IMAGE_MODELS = ["gemini-2.5-flash-image", "imagen-3.0-generate-002"]


# =====================================================
# 1. ДАННЫЕ ПРОЕКТА И ЧИСТЫЕ ФУНКЦИИ (без Streamlit)
# =====================================================
# <<PURE>>
INK = "#1B2733"
NAVY = "#0A2540"
BLUE = "#1D6FB8"
ORANGE = "#F26B21"
SUN = "#F5A623"
PALETTE = ["#1D6FB8", "#F26B21", "#2A9D8F", "#7C6FD0", "#E0A526", "#5C7080"]

# Города: рус, қаз, широта, коэффициент стоимости строительства (ориентировочный)
CITIES = [
    ("Алматы", "Алматы", 43.24, 1.00),
    ("Астана", "Астана", 51.17, 1.08),
    ("Шымкент", "Шымкент", 42.32, 0.92),
    ("Караганда", "Қарағанды", 49.80, 0.97),
    ("Актобе", "Ақтөбе", 50.28, 0.95),
    ("Атырау", "Атырау", 47.11, 1.15),
    ("Актау", "Ақтау", 43.65, 1.12),
    ("Павлодар", "Павлодар", 52.29, 0.96),
    ("Усть-Каменогорск", "Өскемен", 49.95, 0.95),
    ("Костанай", "Қостанай", 53.21, 0.96),
    ("Тараз", "Тараз", 42.90, 0.90),
    ("Кызылорда", "Қызылорда", 44.85, 0.91),
]

# Тип объекта: рус, қаз, базовая ставка ₸/м² (предчистовая отделка, Алматы)
BUILD_TYPES = [
    ("Индивидуальный жилой дом", "Жеке тұрғын үй", 260000),
    ("Квартира (ремонт и отделка)", "Пәтер (жөндеу және әрлеу)", 200000),
    ("Кафе или ресторан", "Кафе немесе мейрамхана", 330000),
    ("Общественное здание", "Қоғамдық ғимарат", 380000),
    ("Выставочный павильон", "Көрме павильоны", 420000),
    ("Офис", "Кеңсе", 310000),
    ("Образовательное здание", "Білім беру ғимараты", 360000),
]

FINISH = [
    ("Черновая отделка", "Қара әрлеу", 0.80),
    ("Предчистовая отделка", "Тазалауға дайын әрлеу", 1.00),
    ("Чистовая отделка", "Таза әрлеу", 1.25),
    ("Премиальная отделка", "Премиум әрлеу", 1.70),
]

# Этапы стройки: рус, қаз, доля бюджета, старт (доля срока), длительность (доля срока)
STAGES = [
    ("Фундамент и конструкции", "Іргетас және конструкциялар", 0.15, 0.00, 0.22),
    ("Основные строительные работы", "Негізгі құрылыс жұмыстары", 0.45, 0.15, 0.45),
    ("Кровля", "Шатыр", 0.10, 0.55, 0.17),
    ("Инженерные системы", "Инженерлік жүйелер", 0.15, 0.50, 0.35),
    ("Отделка", "Әрлеу жұмыстары", 0.10, 0.75, 0.25),
    ("Прочие расходы", "Өзге шығындар", 0.05, 0.88, 0.12),
]

ZONES = [
    ("Жилая / Основная", "Тұрғын / Негізгі", "#7FB8E6"),
    ("Общественная", "Қоғамдық", "#F6C177"),
    ("Санузел / Тех", "Санитарлық / Тех", "#8ED1C2"),
    ("Вспомогательная", "Қосалқы", "#C9C3E6"),
]

# Ориентиры комфортных площадей (учебные, не нормативная проверка): шаблон, мин., макс., м²
GUIDE = [
    (r"санузел|санузл|санитар|ванн|туалет", 2.5, 12),
    (r"спальн|жатын|детск|балалар|мастер", 9, 22),
    (r"гостин|қонақ", 16, 45),
    (r"зал", 20, 150),
    (r"кухн|асүй|цех|дайындау", 7, 35),
    (r"прихож|холл|дәліз|кіреберіс|коридор", 4, 18),
    (r"кабинет", 7, 15),
    (r"склад|қойма|кладов|гардероб", 2, 25),
]

# Пресеты экспликации: целевая площадь, комнаты (рус, қаз, зона, м²)
PRESETS = {
    "house": (120, [
        ("Гостиная + кухня", "Қонақ бөлме + асүй", 1, 38),
        ("Мастер-спальня", "Негізгі жатын бөлме", 0, 18),
        ("Спальня 2", "Жатын бөлме 2", 0, 14),
        ("Спальня 3", "Жатын бөлме 3", 0, 13),
        ("Санузлы", "Санитарлық тораптар", 2, 9),
        ("Холл / Котельная / Кладовая", "Холл / Қазандық / Қойма", 3, 16),
    ]),
    "flat": (65, [
        ("Гостиная-кухня", "Қонақ бөлме-асүй", 1, 24),
        ("Спальня", "Жатын бөлме", 0, 16),
        ("Детская", "Балалар бөлмесі", 0, 12),
        ("Санузел", "Санитарлық торап", 2, 5),
        ("Прихожая / Гардероб", "Дәліз / Гардероб", 3, 8),
    ]),
    "cafe": (90, [
        ("Зал гостей", "Негізгі зал", 1, 45),
        ("Кухня / Цех", "Асүй / Дайындау", 2, 22),
        ("Склад и персонал", "Қойма және персонал", 3, 13),
        ("Санузлы", "Санитарлық тораптар", 2, 10),
    ]),
}
PRESET_LABELS = {
    "house": ("Жилой дом (120 м²)", "Тұрғын үй (120 м²)"),
    "flat": ("Квартира (65 м²)", "Пәтер (65 м²)"),
    "cafe": ("Кафе (90 м²)", "Кафе (90 м²)"),
}

# Материалы: ключ, рус, қаз, поверхность, покрытие 1 ед. (м²), запас, ед. рус, ед. қаз, цена ₸
MATERIALS = [
    ("paint", "Краска (2 слоя)", "Бояу (2 қабат)", "wall", 5.0, 1.10, "л", "л", 3500),
    ("plaster", "Штукатурка гипсовая (мешок 30 кг)", "Гипс сылақ (30 кг қап)", "wall", 3.5, 1.10, "мешок", "қап", 2400),
    ("wallpaper", "Обои (рулон 5,3 м²)", "Тұсқағаз (5,3 м² орам)", "wall", 5.3, 1.15, "рулон", "орам", 9000),
    ("laminate", "Ламинат (упаковка 2,2 м²)", "Ламинат (2,2 м² қаптама)", "floor", 2.2, 1.07, "уп.", "қаптама", 16500),
    ("tile", "Плитка на пол", "Едендік плитка", "floor", 1.0, 1.10, "м²", "м²", 6500),
    ("drywall", "Гипсокартон на потолок (лист 3 м²)", "Төбеге гипсокартон (3 м² парақ)", "ceil", 3.0, 1.10, "лист", "парақ", 2800),
]

# Стили: рус, қаз, палитра, материалы рус, материалы қаз
STYLES = [
    ("Современный", "Заманауи", ["#1F2937", "#9CA3AF", "#E5E7EB", "#0EA5A4", "#F59E0B"],
     "стекло, бетон, металл, дерево", "әйнек, бетон, металл, ағаш"),
    ("Минимализм", "Минимализм", ["#FFFFFF", "#E5E7EB", "#9CA3AF", "#374151", "#111827"],
     "белая штукатурка, бетон, светлое дерево", "ақ сылақ, бетон, ашық ағаш"),
    ("Хай-тек", "Хай-тек", ["#0B1220", "#64748B", "#CBD5E1", "#38BDF8", "#F43F5E"],
     "сталь, стекло, композитные панели", "болат, әйнек, композит панельдер"),
    ("Бионическая архитектура", "Бионикалық сәулет", ["#14532D", "#65A30D", "#D9F99D", "#92400E", "#FDE68A"],
     "дерево, гнутые панели, зелёные кровли", "ағаш, иілген панельдер, жасыл шатыр"),
    ("Неофутуризм", "Неофутуризм", ["#111827", "#6366F1", "#A78BFA", "#22D3EE", "#F9FAFB"],
     "композит, стеклопластик, LED-подсветка", "композит, шыныпластик, LED жарығы"),
    ("Эко-архитектура", "Эко-сәулет", ["#365314", "#A3A380", "#D6CCC2", "#8B5E34", "#F5EBE0"],
     "дерево, глина, камень, переработанные материалы", "ағаш, саз, тас, қайта өңделген материалдар"),
    ("Деконструктивизм", "Деконструктивизм", ["#18181B", "#71717A", "#D4D4D8", "#DC2626", "#FACC15"],
     "металл, бетон, стекло под углом", "металл, бетон, бұрышпен қойылған әйнек"),
    ("Национальный современный стиль", "Заманауи ұлттық стиль", ["#0EA5E9", "#FDE047", "#1E3A8A", "#F8FAFC", "#B45309"],
     "кирпич, камень, орнамент, дерево", "кірпіш, тас, ою-өрнек, ағаш"),
    ("Смешанный стиль", "Аралас стиль", ["#334155", "#B45309", "#0D9488", "#E2E8F0", "#FBBF24"],
     "сочетание фактур: кирпич, стекло, дерево", "текстуралар үйлесімі: кірпіш, әйнек, ағаш"),
]

IDEA_TYPES = [
    ("Жилой дом", "Тұрғын үй"), ("Общественное здание", "Қоғамдық ғимарат"),
    ("Выставочный павильон", "Көрме павильоны"), ("Кафе", "Кафе"), ("Музей", "Мұражай"),
    ("Образовательное здание", "Білім беру ғимараты"),
    ("Малые архитектурные формы", "Шағын сәулеттік пішіндер"), ("Ландшафтный объект", "Ландшафтық нысан"),
]

CHALLENGES = [
    ("Спроектируй студию 28 м² для фотографа: свет с севера и место для хранения.",
     "Фотографқа арналған 28 м² студия жобала: солтүстіктен жарық және сақтау орны."),
    ("Собери кафе на 90 м² так, чтобы кухня не пересекалась с потоком гостей.",
     "Асүй қонақтар легімен қиылыспайтындай 90 м² кафе құрастыр."),
    ("Уложись в 40 млн ₸: дом 120 м² с террасой. Какая отделка это позволит?",
     "40 млн ₸-ге сыйғыз: террасасы бар 120 м² үй. Қандай әрлеу сәйкес келеді?"),
    ("Найди поворот дома, при котором зимой гостиная получает вечернее солнце.",
     "Қыста қонақ бөлме кешкі күн алатындай үйдің бұрылысын тап."),
    ("Сделай семейную квартиру 65 м² без тёмного коридора.",
     "Қараңғы дәліз жоқ 65 м² отбасылық пәтер жаса."),
]


def fmt(v):
    return f"{v:,.0f}".replace(",", "\u00a0")


def hm(h):
    total = int(round(h * 60)) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


def city_info(name):
    return next((c for c in CITIES if c[0] == name), CITIES[0])


def calc_rate(btype_i, fin_i, city_name):
    value = BUILD_TYPES[btype_i][2] * FINISH[fin_i][2] * city_info(city_name)[3]
    return int(round(value / 1000.0)) * 1000


def zone_index(name):
    for i, z in enumerate(ZONES):
        if name in (z[0], z[1]):
            return i
    return 3


def room_status(name, area):
    low = str(name).lower()
    for pattern, lo, hi in GUIDE:
        if re.search(pattern, low):
            return ("low" if area < lo else "high" if area > hi else "ok"), lo, hi
    return "na", None, None


def declination(n):
    return math.radians(23.44) * math.sin(2 * math.pi * (284 + n) / 365)


def sun_position(lat, n, hour):
    """Высота и азимут солнца (азимут от севера по часовой), град."""
    decl, phi = declination(n), math.radians(lat)
    ha = math.radians(15 * (hour - 12))
    sin_alt = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    den = math.cos(alt) * math.cos(phi)
    if den < 1e-9:
        return math.degrees(alt), 180.0
    cos_az = (math.sin(decl) - math.sin(alt) * math.sin(phi)) / den
    az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    if hour > 12:
        az = 360 - az
    return math.degrees(alt), az


def day_info(lat, n):
    x = -math.tan(math.radians(lat)) * math.tan(declination(n))
    h = math.degrees(math.acos(max(-1.0, min(1.0, x)))) / 15.0
    return 12 - h, 12 + h, 2 * h


def rect_corners(w, d, rot):
    r = math.radians(rot)
    c, s = math.cos(r), math.sin(r)
    return [(x * c - y * s, x * s + y * c) for x, y in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]


def hull(points):
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def split_layout(items, x, y, w, h):
    """Бинарное разбиение участка на прямоугольники пропорционально площадям."""
    if len(items) == 1:
        return [(x, y, w, h, items[0])]
    total = sum(i["area"] for i in items) or 1.0
    acc, k = 0.0, 1
    for idx, it in enumerate(items[:-1], 1):
        acc += it["area"]
        k = idx
        if acc >= total / 2:
            break
    a, b = items[:k], items[k:]
    ra = sum(i["area"] for i in a) / total
    if w >= h:
        wa = w * ra
        return split_layout(a, x, y, wa, h) + split_layout(b, x + wa, y, w - wa, h)
    ha = h * ra
    return split_layout(a, x, y, w, ha) + split_layout(b, x, y + ha, w, h - ha)


def plan_svg(rects, W, H):
    s = 560.0 / max(W, H)
    pad = 48
    vw, vh = W * s + pad * 2, H * s + pad * 2
    o = [
        f'<svg viewBox="0 0 {vw:.0f} {vh:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;max-height:640px;font-family:Manrope,Segoe UI,sans-serif">',
        '<defs><pattern id="pg" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" fill="none" stroke="#1D6FB8" stroke-opacity=".10"/></pattern></defs>',
        f'<rect width="{vw:.0f}" height="{vh:.0f}" fill="#F7FAFC"/><rect width="{vw:.0f}" height="{vh:.0f}" fill="url(#pg)"/>',
    ]
    for x, y, w, h, it in rects:
        px, py, pw, ph = pad + x * s, pad + y * s, w * s, h * s
        fill = ZONES[it["zone"]][2]
        o.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{fill}" fill-opacity=".78" stroke="{INK}" stroke-width="3"/>')
        raw = str(it["name"])
        fs = max(7.5, min(14.0, pw * 0.92 / (max(len(raw), 1) * 0.56), ph * 0.2))
        maxc = max(3, int(pw * 0.92 / (fs * 0.56)))
        label = raw if len(raw) <= maxc else raw[: maxc - 1] + "…"
        cx, cy = px + pw / 2, py + ph / 2
        o.append(f'<text x="{cx:.1f}" y="{cy - 2:.1f}" text-anchor="middle" font-size="{fs:.1f}" font-weight="700" fill="{INK}">{html.escape(label)}</text>')
        if ph > 34:
            o.append(f'<text x="{cx:.1f}" y="{cy + fs * 1.05:.1f}" text-anchor="middle" font-size="{max(fs * 0.85, 7):.1f}" fill="{INK}" fill-opacity=".75">{it["area"]:.1f} м²</text>')
    ex, ey = pad + W * s, pad + H * s
    o.append(f'<path d="M{pad} {pad - 18}H{ex:.1f}M{pad} {pad - 24}V{pad - 12}M{ex:.1f} {pad - 24}V{pad - 12}M{pad - 18} {pad}V{ey:.1f}M{pad - 24} {pad}H{pad - 12}M{pad - 24} {ey:.1f}H{pad - 12}" stroke="{INK}" stroke-width="1.2" fill="none"/>')
    o.append(f'<text x="{pad + W * s / 2:.1f}" y="{pad - 24}" text-anchor="middle" font-size="11" fill="{INK}">{W:.1f} м</text>')
    o.append(f'<text transform="translate({pad - 26} {pad + H * s / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="11" fill="{INK}">{H:.1f} м</text>')
    o.append(f'<g transform="translate({vw - 26:.0f} 30)"><circle r="13" fill="#fff" stroke="{INK}"/><path d="M0 -9L5 7L0 3L-5 7Z" fill="{INK}"/><text y="-17" text-anchor="middle" font-size="10" font-weight="700" fill="{INK}">N</text></g>')
    y0 = vh - 16
    o.append(f'<path d="M{pad} {y0:.0f}H{pad + 2 * s:.1f}M{pad} {y0 - 4:.0f}V{y0 + 4:.0f}M{pad + 2 * s:.1f} {y0 - 4:.0f}V{y0 + 4:.0f}" stroke="{INK}" stroke-width="1.5" fill="none"/>')
    o.append(f'<text x="{pad + 2 * s + 8:.1f}" y="{y0 + 4:.0f}" font-size="10" fill="{INK}">2 м</text>')
    o.append("</svg>")
    return "".join(o)


def sun_scene_svg(corners, shadow, az, alt, night_text):
    cx = cy = 215
    R = 190
    pts = corners + shadow
    ext = max(max(abs(p[0]), abs(p[1])) for p in pts) or 1.0
    s = min((R - 26) / ext, 24.0)
    night = alt <= 0
    bg = "#0A2540" if night else ("#FFEFC9" if alt < 15 else "#E6F2FB")
    fg = "#DCE8F2" if night else INK

    def P(p):
        return f"{cx + p[0] * s:.1f},{cy - p[1] * s:.1f}"

    o = [
        '<svg viewBox="0 0 430 430" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;max-height:520px;font-family:Manrope,Segoe UI,sans-serif">',
        f'<rect width="430" height="430" fill="{bg}"/>',
        f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{fg}" stroke-opacity=".3" stroke-dasharray="4 6"/>',
    ]
    for lab, ang in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        lx = cx + (R - 12) * math.sin(math.radians(ang))
        ly = cy - (R - 12) * math.cos(math.radians(ang)) + 4
        o.append(f'<text x="{lx:.0f}" y="{ly:.0f}" text-anchor="middle" font-size="12" font-weight="700" fill="{fg}">{lab}</text>')
    if shadow:
        o.append(f'<polygon points="{" ".join(P(p) for p in hull(shadow))}" fill="#0A2540" fill-opacity=".34"/>')
    o.append(f'<polygon points="{" ".join(P(p) for p in corners)}" fill="#F6C177" stroke="{INK if not night else "#fff"}" stroke-width="2.5"/>')
    if night:
        o.append(f'<text x="{cx}" y="46" text-anchor="middle" font-size="14" fill="{fg}">🌙 {html.escape(night_text)}</text>')
    else:
        sx = cx + (R - 42) * math.sin(math.radians(az))
        sy = cy - (R - 42) * math.cos(math.radians(az))
        o.append(f'<line x1="{cx}" y1="{cy}" x2="{sx:.1f}" y2="{sy:.1f}" stroke="{SUN}" stroke-width="1.5" stroke-dasharray="5 5"/>')
        o.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="22" fill="{SUN}" fill-opacity=".25"/><circle cx="{sx:.1f}" cy="{sy:.1f}" r="12" fill="{SUN}"/>')
    o.append("</svg>")
    return "".join(o)
# <<END PURE>>


# =====================================================
# 2. ЯЗЫК И ВСПОМОГАТЕЛЬНЫЙ UI
# =====================================================

def get_lang():
    return st.session_state.setdefault("lang", "ru")


def t(ru, kk):
    return kk if get_lang() == "kk" else ru


def set_state(key, value):
    st.session_state[key] = value


def set_page(page):
    st.session_state.page = page


def H(s):
    return " ".join(s.split())


def md(s):
    st.markdown(H(s), unsafe_allow_html=True)


def esc(v):
    return html.escape(str(v))


def page_head(icon, title, desc):
    md(f'<div class="pw-head"><div class="pw-ico">{icon}</div><div><div class="pw-title">{esc(title)}</div><div class="pw-desc">{esc(desc)}</div></div></div>')


def style_fig(fig, h=340):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.55)",
        font=dict(family="Manrope, sans-serif", color=INK), legend=dict(orientation="h", y=-0.12),
    )
    return fig


def show_fig(fig, h=340):
    st.plotly_chart(style_fig(fig, h), use_container_width=True, config={"displayModeBar": False})


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Unbounded:wght@500;700&display=swap');
:root{--navy:#0A2540;--blue:#1D6FB8;--paper:#EDF2F5;--ink:#1B2733;--line:#C9D6E0;--red:#F26B21;--redd:#D9531E}
.stApp{background-color:var(--paper);color:var(--ink);
background-image:linear-gradient(rgba(29,111,184,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(29,111,184,.07) 1px,transparent 1px),linear-gradient(rgba(29,111,184,.04) 1px,transparent 1px),linear-gradient(90deg,rgba(29,111,184,.04) 1px,transparent 1px);
background-size:120px 120px,120px 120px,24px 24px,24px 24px}
.stApp,.stApp p,.stApp label,.stApp li,.stApp input,.stApp textarea,.stApp button{font-family:'Manrope','Segoe UI',system-ui,sans-serif}
[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}
.block-container{max-width:1200px;padding-top:2.4rem;padding-bottom:4rem}
.stApp h2{font-family:'Unbounded','Manrope',sans-serif;font-size:1.3rem;font-weight:700;color:var(--navy)}
.stApp h3{font-family:'Unbounded','Manrope',sans-serif;font-size:1.05rem;font-weight:500;color:var(--navy)}

/* боковая панель */
[data-testid="stSidebar"]{background:var(--navy);border-right:0}
[data-testid="stSidebar"] *{color:#DCE8F2}
[data-testid="stSidebar"] .stButton>button{background:transparent;border:0;border-bottom:1px solid rgba(255,255,255,.09);border-radius:0;justify-content:flex-start;text-align:left;padding:10px 8px 10px 12px;min-height:0;font-weight:600;box-shadow:none}
[data-testid="stSidebar"] .stButton>button p{text-align:left;color:#DCE8F2}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(255,255,255,.07);border-color:rgba(255,255,255,.09)}
[data-testid="stSidebar"] .stButton>button[kind="primary"],[data-testid="stSidebar"] .stButton>button[data-testid="stBaseButton-primary"]{background:rgba(255,255,255,.09);box-shadow:inset 4px 0 0 var(--red)}
[data-testid="stSidebar"] .stButton>button[kind="primary"] p,[data-testid="stSidebar"] .stButton>button[data-testid="stBaseButton-primary"] p{color:#fff;font-weight:800}
[data-testid="stSidebar"] div[data-baseweb="select"]>div,[data-testid="stSidebar"] [data-baseweb="input"],[data-testid="stSidebar"] input{background:rgba(255,255,255,.08)!important;border-color:rgba(255,255,255,.2)!important;color:#fff!important;-webkit-text-fill-color:#fff!important}
[data-testid="stSidebar"] div[data-baseweb="select"] svg{fill:#fff}
[data-testid="stSidebar"] [data-baseweb="input"] button{background:transparent;border:0}
.pw-brand{display:flex;gap:12px;align-items:center;padding:6px 2px 14px}
.pw-logo{width:44px;height:44px;border:2px solid #BFE3FF;display:flex;align-items:center;justify-content:center;font-size:22px}
.pw-bt{font-family:'Unbounded',sans-serif;font-weight:700;font-size:16px;color:#fff!important}
.pw-bs{font-size:12px;color:#8FB4D4!important}
.pw-side-h{font-size:12px;font-weight:700;color:#8FB4D4!important;margin:16px 0 4px;letter-spacing:.02em}
.pw-side-tag{font-size:13px;line-height:1.45;color:#B9D0E4!important;margin-bottom:10px}

/* три полоски */
[data-testid="stSidebarCollapsedControl"] button,[data-testid="stExpandSidebarButton"],[data-testid="collapsedControl"] button,[data-testid="stSidebarCollapseButton"] button{width:44px;height:44px;background:var(--navy)!important;border-radius:6px;display:flex;align-items:center;justify-content:center;border:1px solid #1B4A75}
[data-testid="stSidebarCollapsedControl"] button>*,[data-testid="stExpandSidebarButton"]>*,[data-testid="collapsedControl"] button>*,[data-testid="stSidebarCollapseButton"] button>*{display:none!important}
[data-testid="stSidebarCollapsedControl"] button::after,[data-testid="stExpandSidebarButton"]::after,[data-testid="collapsedControl"] button::after,[data-testid="stSidebarCollapseButton"] button::after{content:"";display:block;width:20px;height:14px;background:linear-gradient(#fff,#fff) 0 0/100% 2px no-repeat,linear-gradient(var(--red),var(--red)) 0 50%/100% 2px no-repeat,linear-gradient(#fff,#fff) 0 100%/100% 2px no-repeat}

/* кнопки, поля, вкладки */
.stApp .stButton>button{border-radius:6px;border:1px solid var(--line);background:#fff;color:var(--ink);font-weight:700;min-height:42px}
.stApp .stButton>button:hover{border-color:var(--blue);color:var(--blue)}
.stApp .stButton>button[kind="primary"],.stApp .stButton>button[data-testid="stBaseButton-primary"]{background:var(--redd);border-color:var(--redd);color:#fff}
.stApp .stButton>button[kind="primary"] p{color:#fff}
.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"],.stApp div[data-baseweb="select"]>div{border-radius:6px}
.stTabs [data-baseweb="tab-list"]{gap:2px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:auto;padding:10px 16px;background:transparent}
.stTabs [aria-selected="true"] p{color:var(--blue);font-weight:800}
div[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-left:4px solid var(--blue);padding:12px 16px;border-radius:6px}
div[data-testid="stMetricValue"]{font-weight:800;color:var(--navy)}
div[data-testid="stFileUploader"],[data-testid="stForm"]{background:#fff;border:1px dashed #8AA4BA;border-radius:6px;padding:12px}
[data-testid="stChatMessage"]{background:#fff;border:1px solid var(--line);border-radius:6px}

/* свои блоки */
.pw-head{display:flex;gap:16px;align-items:center;margin:0 0 20px;padding-bottom:14px;border-bottom:2px solid var(--navy)}
.pw-ico{width:52px;height:52px;border:2px solid var(--navy);display:flex;align-items:center;justify-content:center;font-size:25px;background:#fff;flex:none}
.pw-title{font-family:'Unbounded',sans-serif;font-weight:700;font-size:24px;color:var(--navy);line-height:1.15}
.pw-desc{color:#43586B;font-size:15px;margin-top:4px;max-width:760px}
.pw-card{background:#fff;border:1px solid var(--line);border-top:3px solid var(--blue);border-radius:6px;padding:16px 18px;margin-bottom:12px;color:var(--ink)}
.pw-note{background:#fff;border:1px solid var(--line);border-left:4px solid var(--red);border-radius:6px;padding:14px 18px;margin-bottom:10px;color:var(--ink);line-height:1.55}
.pw-k{font-size:12.5px;color:#5A6F82;margin-bottom:2px}
.pw-b{font-weight:700;font-size:15px;color:var(--navy)}
.pw-lg{display:inline-flex;align-items:center;gap:7px;margin:8px 16px 0 0;font-size:13.5px;color:var(--ink)}
.pw-lg i{width:14px;height:14px;border:1.5px solid var(--ink);display:inline-block}
.pw-sev{display:inline-block;padding:2px 10px;border-radius:3px;font-size:12.5px;font-weight:800;color:#fff}
.pw-sev.hi{background:#C0392B}.pw-sev.mid{background:#C97A00}.pw-sev.lo{background:#2E8B57}
.pw-sw{display:inline-block;width:62px;height:62px;border:1px solid var(--ink);margin:6px 8px 0 0;vertical-align:top}
.pw-mod{background:#fff;border:1px solid var(--line);border-radius:6px 6px 0 0;padding:16px;min-height:150px;border-bottom:0}
.pw-mico{width:38px;height:38px;border:1.5px solid var(--navy);display:flex;align-items:center;justify-content:center;font-size:19px;margin-bottom:10px}
.pw-mt{font-weight:800;font-size:15.5px;color:var(--navy);margin-bottom:5px}
.pw-md{font-size:13.5px;color:#43586B;line-height:1.45}

/* главная панель */
.pw-hero{background-color:var(--navy);background-image:linear-gradient(rgba(191,227,255,.10) 1px,transparent 1px),linear-gradient(90deg,rgba(191,227,255,.10) 1px,transparent 1px);background-size:28px 28px;border:1px solid #123A5E;border-radius:8px;padding:36px 38px;margin-bottom:22px}
.pw-hero,.pw-hero div,.pw-hero li{color:#fff}
.pw-hero-grid{display:grid;grid-template-columns:1.2fr .8fr;gap:34px;align-items:center}
.pw-hero-t{font-family:'Unbounded',sans-serif;font-weight:700;font-size:clamp(30px,4.4vw,52px);line-height:1.05}
.pw-hero .pw-hero-l{font-size:19px;font-weight:700;margin:18px 0 4px}
.pw-help{list-style:none;padding:0;margin:0}
.pw-help li{padding:10px 0;border-bottom:1px solid rgba(255,255,255,.16);font-size:16px;line-height:1.4}
.dr{fill:none;stroke:#BFE3FF;stroke-width:2.2;stroke-linecap:square;stroke-dasharray:1;stroke-dashoffset:1;animation:draw 3.2s ease-out .3s forwards}
@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@media (prefers-reduced-motion:reduce){.dr{animation:none;stroke-dashoffset:0}}
@media (max-width:900px){.pw-hero-grid{grid-template-columns:1fr}.pw-hero-art{display:none}.pw-hero{padding:24px 20px}}
</style>
"""

HERO_SVG = (
    '<svg viewBox="0 0 240 206" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">'
    '<path class="dr" pathLength="1" d="M12 12H228V178H12Z"/>'
    '<path class="dr" pathLength="1" style="animation-delay:1.2s" d="M120 12V96M12 96H84M104 96H160M160 96V178M160 134H228"/>'
    '<path class="dr" pathLength="1" style="animation-delay:2.1s" d="M84 96A20 20 0 0 1 104 116M196 134A18 18 0 0 0 214 152"/>'
    '<path class="dr" pathLength="1" style="animation-delay:2.7s" d="M12 194H228M12 189V199M228 189V199"/>'
    '<text x="120" y="188" text-anchor="middle" font-size="10" fill="#BFE3FF">12 м</text>'
    '<circle cx="204" cy="36" r="9" fill="#F26B21"/></svg>'
)

NAV = [
    ("home", "🏠", "Главная", "Басты бет"),
    ("planner", "📐", "Конструктор плана", "Жоспар конструкторы"),
    ("budget", "💰", "Смета и сроки", "Смета және мерзім"),
    ("sun", "☀️", "Солнце и тени", "Күн және көлеңке"),
    ("materials", "🧱", "Материалы", "Материалдар"),
    ("tools", "🧮", "Масштаб и тренажёр", "Масштаб және жаттығу"),
    ("analysis", "🔍", "Анализ плана (ИИ)", "Жоспарды талдау (ЖИ)"),
    ("ideas", "💡", "Генератор идей", "Идеялар генераторы"),
    ("chat", "💬", "ИИ-архитектор", "ЖИ-сәулетші"),
]

DESC = {
    "planner": ("Список комнат превращается в план этажа с размерами, балансом площадей и проверкой комфорта.",
                "Бөлмелер тізімі өлшемі, аудан теңгерімі және жайлылық тексеруі бар қабат жоспарына айналады."),
    "budget": ("Смета в тенге по городу и отделке, диаграмма статей и график строительства по месяцам.",
               "Қала мен әрлеу бойынша теңгемен смета, баптар диаграммасы және айлар бойынша құрылыс кестесі."),
    "sun": ("Положение солнца и тень дома в любой день и час. Подбор козырька для южных окон.",
            "Кез келген күн мен сағаттағы күн орны және үй көлеңкесі. Оңтүстік терезелерге қалқа таңдау."),
    "materials": ("Сколько нужно краски, плитки, ламината и гипсокартона на комнату, и во сколько это обойдётся.",
                  "Бөлмеге қанша бояу, плитка, ламинат және гипсокартон керек және бағасы қанша."),
    "tools": ("Перевод масштабов и единиц, площадь, а ещё тренажёр с очками и серией верных ответов.",
              "Масштаб пен бірліктерді аудару, аудан және ұпай мен дұрыс жауап сериясы бар жаттықтырғыш."),
    "analysis": ("Загрузи чертёж: ИИ найдёт комнаты и проблемы и поставит оценки по пяти критериям.",
                 "Сызбаны жүкте: ЖИ бөлмелер мен кемшіліктерді тауып, бес критерий бойынша баға қояды."),
    "ideas": ("Выбери стиль и получи палитру, концепцию здания и визуальный эскиз.",
              "Стильді таңда да, палитра, ғимарат тұжырымдамасы және көрнекі нобай ал."),
    "chat": ("Короткие вопросы про композицию, материалы фасада и оформление чертежей.",
             "Композиция, қасбет материалдары және сызба рәсімдеу туралы қысқа сұрақтар."),
}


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


def _build_config(max_tokens, thinking_level):
    safe_max = min(max(int(max_tokens), 256), 65536)
    if thinking_level:
        try:
            return types.GenerateContentConfig(
                max_output_tokens=safe_max,
                thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
            )
        except Exception:
            pass
    return types.GenerateContentConfig(max_output_tokens=safe_max)


def ai_fail(error, prefix):
    text = str(error)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        st.error(t("Исчерпан лимит запросов к Gemini API (429). Проверьте квоту в Google AI Studio или повторите позже.",
                   "Gemini API сұраныс лимиті асты (429). Google AI Studio квотасын тексеріңіз немесе кейінірек қайталаңыз."))
    else:
        st.error(f"{prefix}: {error}")


def generate_answer(prompt, image=None, max_tokens=8192, thinking_level="MEDIUM"):
    api_key = get_api_key()
    if not api_key:
        st.error(t("Не найден GEMINI_API_KEY. Добавьте ключ в Secrets проекта Streamlit.",
                   "GEMINI_API_KEY табылмады. Кілтті Streamlit Secrets бөліміне қосыңыз."))
        return None
    rule = t("Отвечай строго на русском языке.", "Жауапты қатаң түрде қазақ тілінде бер.")
    try:
        client = get_client(api_key)
        contents = [f"{prompt}\n\n{rule}"]
        if image is not None:
            contents.append(types.Part.from_bytes(data=image, mime_type="image/jpeg"))
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=_build_config(max_tokens, thinking_level)
        )
        if response.candidates and "MAX_TOKENS" in str(getattr(response.candidates[0], "finish_reason", "")):
            st.warning(t("Ответ достиг лимита длины и мог обрезаться. Уточните запрос.",
                         "Жауап ұзындық лимитіне жетіп, қысқарып қалуы мүмкін. Сұранысты нақтылаңыз."))
        return response.text
    except Exception as error:
        ai_fail(error, "Gemini API")
        return None


def generate_concept_image(prompt):
    api_key = get_api_key()
    if not api_key:
        st.error(t("Не найден GEMINI_API_KEY.", "GEMINI_API_KEY табылмады."))
        return None
    try:
        client = get_client(api_key)
        for img_model in IMAGE_MODELS:
            try:
                if img_model.startswith("imagen-"):
                    result = client.models.generate_images(
                        model=img_model, prompt=prompt,
                        config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio="16:9"),
                    )
                    if result.generated_images:
                        return Image.open(io.BytesIO(result.generated_images[0].image.image_bytes))
                else:
                    response = client.models.generate_content(
                        model=img_model, contents=prompt,
                        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                    )
                    if response.candidates:
                        for part in response.candidates[0].content.parts:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                return Image.open(io.BytesIO(inline.data))
            except Exception:
                continue
        st.warning(t("Не удалось сгенерировать изображение. Проверьте доступ к модели изображений.",
                     "Нобай жасалмады. Сурет моделіне қолжетімділікті тексеріңіз."))
        return None
    except Exception as error:
        ai_fail(error, t("Ошибка генерации изображения", "Сурет жасау қатесі"))
        return None


# =====================================================
# 4. ИЗОБРАЖЕНИЯ И JSON
# =====================================================

def load_image(uploaded_file):
    try:
        data = uploaded_file.getvalue()
        if uploaded_file.name.lower().endswith(".pdf"):
            doc = fitz.open(stream=data, filetype="pdf")
            if len(doc) == 0:
                raise ValueError("PDF-файл пустой.")
            pix = doc.load_page(0).get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        else:
            image = Image.open(io.BytesIO(data)).convert("RGB")
        image.thumbnail((1200, 1200))
        return image
    except Exception as error:
        st.error(f"{t('Не удалось открыть файл', 'Файлды ашу мүмкін болмады')}: {error}")
        return None


def image_to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80, optimize=True)
    return buf.getvalue()


def enhance(image):
    try:
        lab = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        return Image.fromarray(cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2RGB))
    except Exception:
        return image


@st.cache_data(show_spinner=False)
def enhance_cached(image_bytes):
    return image_to_bytes(enhance(Image.open(io.BytesIO(image_bytes)).convert("RGB")))


def extract_json(text):
    if not text:
        raise ValueError("ИИ вернул пустой ответ.")
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```[\s\S]*$", "", cleaned).strip()
    start = cleaned.find("{")
    if start == -1:
        raise ValueError("В ответе ИИ не найден JSON.")
    candidate = cleaned[start:]
    end = candidate.rfind("}")
    if end != -1:
        try:
            return json.loads(candidate[: end + 1])
        except json.JSONDecodeError:
            pass
    repaired = candidate + ('"' if candidate.count('"') % 2 else "")
    repaired += "]" * max(0, repaired.count("[") - repaired.count("]"))
    repaired += "}" * max(0, repaired.count("{") - repaired.count("}"))
    try:
        return json.loads(repaired)
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON error: {error}")


def safe_list(v):
    return v if isinstance(v, list) else ([] if v is None else [v])


def safe_text(v, default=None):
    if default is None:
        default = t("Не указано", "Көрсетілмеген")
    if v is None or v == "":
        return default
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)


def sev_class(s):
    s = str(s).lower()
    if any(k in s for k in ("выс", "жоғар", "high")):
        return "hi"
    if any(k in s for k in ("сред", "орта", "med")):
        return "mid"
    return "lo"


PLAN_PROMPT = """
Ты опытный архитектор-консультант. Проанализируй загруженный архитектурный план.

Оцени: функциональное зонирование, состав помещений, примерные площади (если читаются), взаимосвязь помещений,
удобство передвижения, входы и проходы, логичность планировки, естественное освещение (если читается), недостатки.

Правила точности:
- Не выдумывай размеры и площади. Если информация не читается, прямо укажи это.
- Не утверждай, что выполнил проверку строительных нормативов или СНиП/СП.
- Не выдавай предположения за точные измерения.
- Каждая рекомендация: 2–3 содержательных предложения (что улучшить, почему, какой вариант рассмотреть).

Верни результат строго в формате JSON:
{
  "summary": "Общая характеристика планировки",
  "scores": {"zoning": 0, "circulation": 0, "light": 0, "ergonomics": 0, "compactness": 0},
  "apartment": {"building_type": "...", "total_area": "... или неизвестно", "floors": "... или неизвестно", "description": "..."},
  "rooms": [{"name": "...", "area": "... или неизвестно", "zone": "...", "description": "..."}],
  "connections": ["Описание связи между помещениями"],
  "problems": [{"severity": "Высокая, средняя или низкая", "issue": "...", "advice": "..."}],
  "recommendations": ["Развёрнутая рекомендация"]
}

scores — целые оценки от 0 до 10 (зонирование, проходы, свет, эргономика, компактность).
Ограничения: не более 12 помещений, не более 5 проблем, от 3 до 6 рекомендаций.
Ответ — только валидный JSON без текста до и после.
"""


def to_md(result):
    lines = ["# PLANWISE AI", "", f"## {t('Общая характеристика', 'Жалпы сипаттама')}", safe_text(result.get("summary")), ""]
    apartment = result.get("apartment", {})
    if isinstance(apartment, dict):
        lines.append(f"## {t('Информация об объекте', 'Нысан туралы мәлімет')}")
        lines += [f"- **{k}:** {safe_text(v)}" for k, v in apartment.items()]
        lines.append("")
    lines.append(f"## {t('Помещения', 'Бөлмелер')}")
    for room in safe_list(result.get("rooms")):
        if isinstance(room, dict):
            lines += [f"- **{safe_text(room.get('name'))}**: {safe_text(room.get('area'))}, {safe_text(room.get('zone'))}",
                      f"  - {safe_text(room.get('description'))}"]
    lines += ["", f"## {t('Связи', 'Байланыстар')}"] + [f"- {safe_text(c)}" for c in safe_list(result.get("connections"))]
    lines += ["", f"## {t('Проблемы', 'Кемшіліктер')}"]
    for p in safe_list(result.get("problems")):
        if isinstance(p, dict):
            lines += [f"- **{safe_text(p.get('severity'))}:** {safe_text(p.get('issue'))}", f"  - {safe_text(p.get('advice'))}"]
        else:
            lines.append(f"- {safe_text(p)}")
    lines += ["", f"## {t('Рекомендации', 'Ұсыныстар')}"] + [f"- {safe_text(r)}" for r in safe_list(result.get("recommendations"))]
    return "\n".join(lines)


def make_text_md(title, subtitle, body):
    return f"# PLANWISE AI\n## {title}\n*{subtitle}*\n\n{body}\n"


# =====================================================
# 5. БОКОВАЯ ПАНЕЛЬ
# =====================================================

def sidebar():
    ss = st.session_state
    ss.setdefault("page", "home")
    ss.setdefault("proj_city", "Алматы")
    ss.setdefault("proj_area", 120.0)
    ss.setdefault("proj_type", 0)
    with st.sidebar:
        md('<div class="pw-brand"><div class="pw-logo">📐</div><div><div class="pw-bt">PLANWISE AI</div><div class="pw-bs">Archmind team</div></div></div>')
        md(f'<div class="pw-side-tag">{esc(t("Планируй, считай и проверяй идеи прямо в браузере.", "Жоспарла, есепте және идеяларды тікелей браузерде тексер."))}</div>')
        md(f'<div class="pw-side-h">{esc(t("Функции", "Функциялар"))}</div>')
        for key, icon, ru, kk in NAV:
            st.button(f"{icon}  {t(ru, kk)}", key=f"nav_{key}", on_click=set_page, args=(key,),
                      type="primary" if ss.page == key else "secondary", use_container_width=True)
        md(f'<div class="pw-side-h">{esc(t("Мой проект", "Менің жобам"))}</div>')
        st.selectbox(t("Город", "Қала"), [c[0] for c in CITIES], format_func=lambda n: t(n, city_info(n)[1]), key="proj_city")
        st.number_input(t("Площадь, м²", "Аудан, м²"), 10.0, 10000.0, step=5.0, key="proj_area")
        st.selectbox(t("Тип объекта", "Нысан түрі"), list(range(len(BUILD_TYPES))),
                     format_func=lambda i: t(BUILD_TYPES[i][0], BUILD_TYPES[i][1]), key="proj_type")
        md(f'<div class="pw-side-h">{esc("Язык / Тіл")}</div>')
        st.radio("lang", ["ru", "kk"], format_func=lambda c: {"ru": "Русский", "kk": "Қазақша"}[c],
                 key="lang", horizontal=True, label_visibility="collapsed")


# =====================================================
# 6. СТРАНИЦЫ
# =====================================================

def page_home():
    ss = st.session_state
    city = city_info(ss.proj_city)
    area = ss.proj_area
    rate = calc_rate(ss.proj_type, 1, ss.proj_city)
    n = date.today().timetuple().tm_yday
    rise, sset, dl = day_info(city[2], n)
    helps = [
        t("Собрать план этажа из списка комнат", "Бөлмелер тізімінен қабат жоспарын құрастыруға"),
        t("Посчитать смету в тенге и сроки стройки", "Теңгемен сметаны және құрылыс мерзімін есептеуге"),
        t("Увидеть тень дома в любой день и час", "Үй көлеңкесін кез келген күн мен сағатта көруге"),
        t("Рассчитать краску, плитку и ламинат", "Бояу, плитка және ламинатты есептеуге"),
        t("Разобрать чертёж с ИИ и получить оценки", "Сызбаны ЖИ-мен талдап, баға алуға"),
        t("Придумать концепцию и эскиз фасада", "Тұжырымдама мен қасбет нобайын ойлап табуға"),
    ]
    items = "".join(f"<li>{esc(h)}</li>" for h in helps)
    md(f'<div class="pw-hero"><div class="pw-hero-grid"><div><div class="pw-hero-t">PLANWISE AI</div>'
       f'<div class="pw-hero-l">{esc(t("PLANWISE поможет тебе:", "PLANWISE саған көмектеседі:"))}</div><ul class="pw-help">{items}</ul></div>'
       f'<div class="pw-hero-art">{HERO_SVG}</div></div></div>')

    st.subheader(t("Твой проект сейчас", "Жобаң қазір"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("Площадь", "Аудан"), f"{area:.0f} м²")
    c2.metric(t("Город", "Қала"), t(city[0], city[1]), help=f"{t('Коэффициент стоимости строительства', 'Құрылыс құнының коэффициенті')}: {city[3]:.2f}")
    c3.metric(t("Смета, предчистовая", "Смета, тазалауға дайын"), f"{area * rate / 1e6:.1f} " + t("млн ₸", "млн ₸"))
    c4.metric(t("Световой день сегодня", "Бүгінгі жарық күн"), f"{dl:.1f} " + t("ч", "сағ"))

    st.subheader(t("Что можно сделать", "Не істеуге болады"))
    cols = st.columns(4)
    for i, (key, icon, ru, kk) in enumerate(NAV[1:]):
        with cols[i % 4]:
            md(f'<div class="pw-mod"><div class="pw-mico">{icon}</div><div class="pw-mt">{esc(t(ru, kk))}</div><div class="pw-md">{esc(t(*DESC[key]))}</div></div>')
            st.button(t("Открыть", "Ашу"), key=f"open_{key}", on_click=set_page, args=(key,), use_container_width=True)

    ch = CHALLENGES[date.today().toordinal() % len(CHALLENGES)]
    st.write("")
    md(f'<div class="pw-note"><div class="pw-k">{esc(t("Задача дня для архитектора", "Бүгінгі сәулетші тапсырмасы"))}</div><div class="pw-b">{esc(t(*ch))}</div></div>')


def load_preset(key, set_area=True):
    ss = st.session_state
    area, rows = PRESETS[key]
    names = [t(z[0], z[1]) for z in ZONES]
    ss.planner_df = pd.DataFrame([{"room": t(r[0], r[1]), "zone": names[r[2]], "area": float(r[3]), "floor": 1} for r in rows])
    ss.planner_lang = get_lang()
    ss.planner_ver = ss.get("planner_ver", 0) + 1
    if set_area:
        ss.proj_area = float(area)


def page_planner():
    ss = st.session_state
    page_head("📐", t("Конструктор плана", "Жоспар конструкторы"),
              t("Опиши комнаты в таблице. Сайт соберёт план этажа, посчитает баланс площадей и сверит комнаты с комфортными ориентирами.",
                "Бөлмелерді кестеге жаз. Сайт қабат жоспарын құрастырып, аудан теңгерімін есептейді және бөлмелерді жайлылық бағдарларымен салыстырады."))
    if "planner_df" not in ss or ss.get("planner_lang") != get_lang():
        load_preset(ss.get("planner_preset", "house"), set_area=False)

    st.selectbox(t("Шаблон экспликации", "Экспликация үлгісі"), list(PRESETS), format_func=lambda k: t(*PRESET_LABELS[k]),
                 key="planner_preset", on_change=lambda: load_preset(st.session_state.planner_preset))
    names = [t(z[0], z[1]) for z in ZONES]
    edited = st.data_editor(
        ss.planner_df, num_rows="dynamic", use_container_width=True, hide_index=True, key=f"planner_ed_{ss.planner_ver}",
        column_config={
            "room": st.column_config.TextColumn(t("Помещение", "Бөлме")),
            "zone": st.column_config.SelectboxColumn(t("Зона", "Аймақ"), options=names),
            "area": st.column_config.NumberColumn(t("Площадь, м²", "Ауданы, м²"), min_value=0.0, step=1.0, format="%.1f"),
            "floor": st.column_config.NumberColumn(t("Этаж", "Қабат"), min_value=1, max_value=10, step=1),
        },
    )
    ss.planner_df = edited
    df = edited.copy()
    df["room"] = df["room"].fillna("").astype(str).replace("", "—")
    df["area"] = pd.to_numeric(df["area"], errors="coerce").fillna(0.0)
    df["floor"] = pd.to_numeric(df["floor"], errors="coerce").fillna(1).astype(int)
    df["zone"] = df["zone"].fillna(names[3])
    df["zi"] = df["zone"].map(zone_index)
    stat = [room_status(r, a) for r, a in zip(df["room"], df["area"])]
    df["status"] = [s[0] for s in stat]

    target = float(ss.proj_area)
    total = float(df["area"].sum())
    graded = df[df["status"] != "na"]
    comfort = (graded["status"] == "ok").mean() * 100 if len(graded) else 100.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("Сумма помещений", "Бөлмелер сомасы"), f"{total:.1f} м²")
    m2.metric(t("Остаток от цели", "Мақсаттан қалдық"), f"{target - total:+.1f} м²")
    m3.metric(t("Припуск на стены (~12%)", "Қабырға қоры (~12%)"), f"{total * 0.12:.1f} м²")
    m4.metric(t("Комнат в комфортных рамках", "Жайлы шектегі бөлмелер"), f"{comfort:.0f}%")
    if target - total < 0:
        st.warning(t("Сумма площадей превышает целевую площадь проекта.", "Бөлмелер ауданының қосындысы жоба ауданынан асып кетті."))

    tabs = st.tabs([t("План этажа", "Қабат жоспары"), t("Графики", "Графиктер"), t("Проверка комфорта", "Жайлылықты тексеру"), t("Разбор ИИ", "ЖИ талдауы")])
    with tabs[0]:
        c1, c2 = st.columns(2)
        floors = sorted(df["floor"].unique().tolist())
        fl = c1.selectbox(t("Этаж", "Қабат"), floors)
        ratio = c2.slider(t("Пропорции плана (длина к ширине)", "Жоспар пропорциясы (ұзындық/ені)"), 1.0, 2.4, 1.35, 0.05)
        sub = df[(df["floor"] == fl) & (df["area"] > 0)]
        if sub.empty:
            st.info(t("Добавьте комнаты с площадью больше нуля.", "Ауданы нөлден үлкен бөлмелер қосыңыз."))
        else:
            items = sorted(({"name": r.room, "zone": int(r.zi), "area": float(r.area)} for r in sub.itertuples()),
                           key=lambda i: (i["zone"], -i["area"]))
            A = sum(i["area"] for i in items)
            W = math.sqrt(A * ratio)
            svg = plan_svg(split_layout(items, 0, 0, W, A / W), W, A / W)
            legend = "".join(f'<span class="pw-lg"><i style="background:{z[2]}"></i>{esc(t(z[0], z[1]))}</span>' for z in ZONES)
            md(f'<div class="pw-card">{svg}<div>{legend}</div></div>')
            st.download_button(t("Скачать план (.svg)", "Жоспарды жүктеу (.svg)"), svg.encode("utf-8"), "planwise_plan.svg", "image/svg+xml")
    with tabs[1]:
        g1, g2 = st.columns(2)
        zsum = df.groupby("zi")["area"].sum().reindex(range(4), fill_value=0)
        fig = go.Figure(go.Pie(labels=names, values=zsum.values, hole=0.55, marker=dict(colors=[z[2] for z in ZONES], line=dict(color=INK, width=1.5)), sort=False))
        fig.update_layout(title=t("Площадь по зонам, м²", "Аймақтар бойынша аудан, м²"))
        with g1:
            show_fig(fig, 340)
        bar = df[df["area"] > 0].sort_values("area")
        fig2 = go.Figure(go.Bar(x=bar["area"], y=bar["room"], orientation="h", marker_color=[ZONES[i][2] for i in bar["zi"]], marker_line=dict(color=INK, width=1)))
        fig2.update_layout(title=t("Площадь по помещениям, м²", "Бөлмелер бойынша аудан, м²"))
        with g2:
            show_fig(fig2, 340)
    with tabs[2]:
        label = {"ok": t("в норме", "қалыпты"), "low": t("маловато", "аздау"), "high": t("великовато", "үлкенірек"), "na": t("нет ориентира", "бағдар жоқ")}
        rows = []
        for room, area, s in zip(df["room"], df["area"], stat):
            rng = f"{s[1]:g}–{s[2]:g}" if s[1] is not None else "—"
            rows.append({t("Помещение", "Бөлме"): room, t("Площадь, м²", "Ауданы, м²"): f"{area:.1f}", t("Ориентир, м²", "Бағдар, м²"): rng, t("Оценка", "Баға"): label[s[0]]})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(t("Ориентиры учебные: типичные диапазоны из проектной практики, это не проверка по СНиП или СП.",
                     "Бағдарлар оқу мақсатында: жобалау тәжірибесіндегі әдеттегі аралықтар, бұл құрылыс нормалары бойынша тексеру емес."))
    with tabs[3]:
        wishes = st.text_area(t("Пожелания для проверки", "Тексеруге арналған тілектер"), height=80,
                              placeholder=t("Например: панорамные окна, открытая кухня, отдельный вход", "Мысалы: панорамалық терезелер, ашық асүй, бөлек кіру"))
        if st.button(t("Проверить зонирование через ИИ", "Аймақтауды ЖИ арқылы тексеру"), type="primary", use_container_width=True):
            prompt = f"""
Ты архитектор-проектировщик. Проанализируй таблицу помещений и баланс площадей.
Тип объекта: {t(BUILD_TYPES[ss.proj_type][0], BUILD_TYPES[ss.proj_type][1])}
Целевая площадь: {target} м²; сумма по таблице: {total:.1f} м²; остаток: {target - total:+.1f} м²
Припуск на стены и узлы (12%): {total * 0.12:.1f} м²
Помещения: {json.dumps(df[["room", "zone", "area", "floor"]].to_dict(orient="records"), ensure_ascii=False)}
Пожелания: {wishes or "Не указаны"}

Дай краткий прикладной разбор: 1) баланс площадей и место под стены и коммуникации; 2) логика зонирования и связей; 3) конкретные правки по составу и площадям.
"""
            with st.spinner(t("Анализирую план...", "Жоспарды талдап жатырмын...")):
                ans = generate_answer(prompt, max_tokens=4500)
                if ans:
                    ss.planner_result = ans
        if ss.get("planner_result"):
            st.markdown(ss.planner_result)
            st.download_button(t("Скачать разбор (.md)", "Талдауды жүктеу (.md)"),
                               make_text_md(t("Разбор планировки", "Жоспарлау талдауы"), f"{target:.0f} м²", ss.planner_result).encode("utf-8"),
                               "planwise_planner.md", "text/markdown")


def page_budget():
    ss = st.session_state
    page_head("💰", t("Смета и сроки", "Смета және мерзім"),
              t("Ставка за м² считается из типа объекта, города и отделки. Меняй параметры: смета, графики и вывод по бюджету обновятся сразу.",
                "1 м² бағасы нысан түрі, қала және әрлеу бойынша есептеледі. Параметрлерді өзгерт: смета, графиктер және бюджет қорытындысы бірден жаңарады."))
    area = float(ss.proj_area)
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input(t("Бюджет, ₸", "Бюджет, ₸"), min_value=0, value=40_000_000, step=1_000_000)
    fin_i = c2.selectbox(t("Уровень отделки", "Әрлеу деңгейі"), list(range(len(FINISH))), index=1, format_func=lambda i: t(FINISH[i][0], FINISH[i][1]))
    reserve_pct = c3.slider(t("Резерв на непредвиденное, %", "Күтпеген шығындар резерві, %"), 0, 30, 10)
    auto = calc_rate(ss.proj_type, fin_i, ss.proj_city)
    rate = auto
    if st.toggle(t("Указать ставку вручную", "Бағаны қолмен көрсету")):
        rate = st.number_input(t("Ставка, ₸ за м²", "Бағасы, 1 м² үшін ₸"), min_value=50_000, max_value=2_000_000, value=int(auto), step=10_000)
    city = city_info(ss.proj_city)
    st.caption(f"{t(city[0], city[1])} × {city[3]:.2f} | {t(BUILD_TYPES[ss.proj_type][0], BUILD_TYPES[ss.proj_type][1])} | "
               f"{t(FINISH[fin_i][0], FINISH[fin_i][1])}: {fmt(rate)} ₸/м²")

    base = area * rate
    reserve = base * reserve_pct / 100
    total = base + reserve
    diff = budget - total
    affordable = budget / (rate * (1 + reserve_pct / 100)) if rate else 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("Бюджет", "Бюджет"), f"{fmt(budget)} ₸")
    m2.metric(t("Итого с резервом", "Резервпен барлығы"), f"{fmt(total)} ₸")
    m3.metric(t("Разница", "Айырмасы"), f"{'+' if diff >= 0 else '-'}{fmt(abs(diff))} ₸")
    m4.metric(t("Хватит на площадь", "Жететін аудан"), f"{affordable:.0f} м²")
    if diff >= 0:
        st.success(t("Бюджет покрывает расчётную сумму.", "Бюджет есептелген соманы жабады."))
    else:
        st.error(t(f"Не хватает {fmt(-diff)} ₸. Смотри график отделки ниже: там видно, какой уровень укладывается в бюджет.",
                   f"{fmt(-diff)} ₸ жетіспейді. Төмендегі әрлеу графигін қара: қай деңгей бюджетке сыятыны көрінеді."))

    g1, g2 = st.columns(2)
    fig = go.Figure(go.Pie(labels=[t(s[0], s[1]) for s in STAGES] + [t("Резерв", "Резерв")],
                           values=[base * s[2] for s in STAGES] + [reserve], hole=0.55,
                           marker=dict(colors=PALETTE + ["#9AA9B7"], line=dict(color="#fff", width=2)), sort=False))
    fig.update_layout(title=t("Куда уходят деньги", "Ақша қайда кетеді"), legend=dict(orientation="v", y=0.5))
    with g1:
        show_fig(fig, 360)
    totals = [calc_rate(ss.proj_type, i, ss.proj_city) * area * (1 + reserve_pct / 100) for i in range(len(FINISH))]
    fig2 = go.Figure(go.Bar(x=[t(f[0], f[1]).replace(" отделка", "").replace(" әрлеу", "") for f in FINISH], y=totals,
                            marker_color=[BLUE if v <= budget else "#C0392B" for v in totals],
                            text=[f"{v / 1e6:.1f}" for v in totals], textposition="outside"))
    fig2.add_hline(y=budget, line_dash="dash", line_color=ORANGE, annotation_text=t("Бюджет", "Бюджет"))
    fig2.update_layout(title=t("Стоимость по уровням отделки, млн ₸", "Әрлеу деңгейлері бойынша құны, млн ₸"), yaxis=dict(range=[0, max(max(totals), budget) * 1.2]))
    with g2:
        show_fig(fig2, 360)

    months = max(2, round(3 + area / 40))
    fig3 = go.Figure()
    for i, s in enumerate(STAGES):
        fig3.add_trace(go.Bar(y=[t(s[0], s[1])], x=[s[4] * months], base=[s[3] * months], orientation="h", marker_color=PALETTE[i],
                              hovertext=f"{t(s[0], s[1])}: {fmt(base * s[2])} ₸", hoverinfo="text", showlegend=False))
    fig3.update_yaxes(autorange="reversed")
    fig3.update_layout(title=t(f"График строительства, около {months} мес.", f"Құрылыс кестесі, шамамен {months} ай"), xaxis_title=t("Месяцы", "Айлар"))
    show_fig(fig3, 300)

    rows = [{t("Статья расходов", "Шығын бабы"): t(s[0], s[1]), t("Доля", "Үлесі"): f"{s[2] * 100:.0f}%", t("Сумма, ₸", "Сомасы, ₸"): fmt(base * s[2])} for s in STAGES]
    rows.append({t("Статья расходов", "Шығын бабы"): t("Резерв", "Резерв"), t("Доля", "Үлесі"): f"{reserve_pct}%", t("Сумма, ₸", "Сомасы, ₸"): fmt(reserve)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(t("Ставки и коэффициенты городов ориентировочные, для учебного расчёта. Не заменяют сметы подрядчика.",
                 "Бағалар мен қала коэффициенттері бағдарлық, оқу есебіне арналған. Мердігер сметасын алмастырмайды."))

    if st.button(t("Получить советы ИИ по экономии", "Үнемдеу бойынша ЖИ кеңесін алу"), use_container_width=True):
        prompt = f"""
Ты консультант по предварительной оценке стоимости строительства.
Тип объекта: {BUILD_TYPES[ss.proj_type][0]}; город: {city[0]}; площадь: {area} м²; отделка: {FINISH[fin_i][0]}
Бюджет: {budget} ₸; ставка: {rate} ₸/м²; расчёт с резервом {reserve_pct}%: {total:.0f} ₸; разница с бюджетом: {diff:.0f} ₸
Дай рекомендации: запас или дефицит, точки экономии, проектные решения, что могло быть упущено и какие данные нужны для точной сметы.
Не выдавай расчёт за рыночную смету. Земля, проектирование, коммуникации и благоустройство не включены, если не заложены в ставку.
"""
        with st.spinner(t("ИИ считает варианты...", "ЖИ нұсқаларды есептеп жатыр...")):
            ans = generate_answer(prompt, max_tokens=4500)
            if ans:
                md(f'<div class="pw-note">{esc(t("Советы ИИ", "ЖИ кеңестері"))}</div>')
                st.markdown(ans)


def sun_path_fig(lat, n_sel, alt_now, az_now):
    labels = [t("21 декабря", "21 желтоқсан"), t("21 марта", "21 наурыз"), t("21 июня", "21 маусым"), t("Выбранная дата", "Таңдалған күн")]
    fig = go.Figure()
    for n, name, col in ((355, labels[0], "#4C9BE8"), (80, labels[1], "#2A9D8F"), (172, labels[2], "#C0392B"), (n_sel, labels[3], SUN)):
        pts = [(sun_position(lat, n, h)) for h in np.arange(3, 21.01, 0.25)]
        pts = [p for p in pts if p[0] > 0]
        if pts:
            fig.add_trace(go.Scatterpolar(theta=[p[1] for p in pts], r=[90 - p[0] for p in pts], mode="lines", name=name,
                                          line=dict(color=col, width=4 if n == n_sel else 2)))
    if alt_now > 0:
        fig.add_trace(go.Scatterpolar(theta=[az_now], r=[90 - alt_now], mode="markers", showlegend=False, marker=dict(size=16, color=SUN, line=dict(color=INK, width=2))))
    fig.update_layout(polar=dict(
        angularaxis=dict(direction="clockwise", rotation=90, tickvals=[0, 90, 180, 270], ticktext=["N", "E", "S", "W"]),
        radialaxis=dict(range=[0, 90], tickvals=[0, 30, 60], ticktext=["90°", "60°", "30°"], angle=45),
        bgcolor="rgba(255,255,255,.6)"), title=t("Путь солнца по небу", "Күннің аспандағы жолы"))
    return fig


def page_sun():
    ss = st.session_state
    city = city_info(ss.proj_city)
    page_head("☀️", t("Солнце и тени", "Күн және көлеңке"),
              t(f"Расчёт для города {city[0]} (широта {city[2]:.1f}°). Двигай время и поворот дома: тень на плане меняется сразу.",
                f"{city[1]} қаласы үшін есеп (ендік {city[2]:.1f}°). Уақытты және үй бұрылысын өзгерт: жоспардағы көлеңке бірден өзгереді."))
    c1, c2, c3 = st.columns(3)
    d = c1.date_input(t("Дата", "Күні"), value=date.today())
    hour = c2.slider(t("Солнечное время, ч", "Күндізгі уақыт, сағ"), 4.0, 22.0, 15.0, 0.25)
    rot = c3.slider(t("Поворот дома, °", "Үй бұрылысы, °"), 0, 90, 0, 5)
    b1, b2, b3 = st.columns(3)
    bw = b1.number_input(t("Ширина дома, м", "Үй ені, м"), 3.0, 80.0, 12.0, 1.0)
    bd = b2.number_input(t("Глубина дома, м", "Үй тереңдігі, м"), 3.0, 80.0, 9.0, 1.0)
    bh = b3.number_input(t("Высота дома, м", "Үй биіктігі, м"), 2.5, 100.0, 7.5, 0.5)

    n = d.timetuple().tm_yday
    alt, az = sun_position(city[2], n, hour)
    rise, sset, dl = day_info(city[2], n)
    corners = rect_corners(bw, bd, rot)
    shadow, length = [], 0.0
    if alt > 0.5:
        length = min(bh / math.tan(math.radians(alt)), 60.0)
        sx, sy = -math.sin(math.radians(az)) * length, -math.cos(math.radians(az)) * length
        shadow = corners + [(x + sx, y + sy) for x, y in corners]

    left, right = st.columns([1, 1])
    with left:
        svg = sun_scene_svg(corners, shadow, az, alt, t("Солнце за горизонтом", "Күн көкжиектен төмен"))
        md(f'<div class="pw-card">{svg}</div>')
    with right:
        show_fig(sun_path_fig(city[2], n, alt, az), 420)
    m = st.columns(5)
    m[0].metric(t("Восход (солнечное время)", "Шығу (күндізгі уақыт)"), hm(rise))
    m[1].metric(t("Закат (солнечное время)", "Бату (күндізгі уақыт)"), hm(sset))
    m[2].metric(t("Длина дня", "Күн ұзақтығы"), f"{dl:.1f} " + t("ч", "сағ"))
    m[3].metric(t("Высота солнца", "Күн биіктігі"), f"{max(alt, 0):.0f}°")
    m[4].metric(t("Длина тени", "Көлеңке ұзындығы"), f"{length:.1f} м" if alt > 0.5 else "—")

    st.subheader(t("Козырёк над южным окном", "Оңтүстік терезенің үстіндегі қалқа"))
    wh = st.number_input(t("Высота окна, м", "Терезе биіктігі, м"), 0.5, 4.0, 1.5, 0.1)
    summer = sun_position(city[2], 172, 12)[0]
    winter = sun_position(city[2], 355, 12)[0]
    depth = wh / math.tan(math.radians(summer))
    cover = min(100.0, depth * math.tan(math.radians(winter)) / wh * 100)
    k1, k2, k3 = st.columns(3)
    k1.metric(t("Высота солнца в июне, полдень", "Маусымдағы күн биіктігі, түс"), f"{summer:.0f}°")
    k2.metric(t("Вылет козырька", "Қалқа ұзындығы"), f"{depth:.2f} м")
    k3.metric(t("Тень на окне в декабре", "Желтоқсандағы терезедегі көлеңке"), f"{cover:.0f}%")
    st.caption(t("Козырёк такого вылета полностью закрывает окно от летнего полуденного солнца и почти не мешает зимнему.",
                 "Мұндай қалқа терезені жазғы түс күнінен толық жауып, қысқы күнге дерлік кедергі келтірмейді."))


def page_materials():
    page_head("🧱", t("Материалы", "Материалдар"),
              t("Введи размеры комнаты, выбери материалы. Сайт посчитает количество с запасом и сумму. Цены можно править прямо в таблице.",
                "Бөлме өлшемін енгіз, материалдарды таңда. Сайт қорымен мөлшерін және соманы есептейді. Бағаларды кестеде өзгертуге болады."))
    c1, c2, c3, c4 = st.columns(4)
    L = c1.number_input(t("Длина, м", "Ұзындығы, м"), 1.0, 50.0, 5.0, 0.1)
    W = c2.number_input(t("Ширина, м", "Ені, м"), 1.0, 50.0, 4.0, 0.1)
    Hh = c3.number_input(t("Высота, м", "Биіктігі, м"), 2.0, 6.0, 2.7, 0.05)
    op = c4.number_input(t("Окна и двери, м²", "Терезе және есік, м²"), 0.0, 60.0, 4.5, 0.5)
    surf = {"wall": max(2 * (L + W) * Hh - op, 0.0), "floor": L * W, "ceil": L * W}
    k1, k2, k3 = st.columns(3)
    k1.metric(t("Стены", "Қабырға"), f"{surf['wall']:.1f} м²")
    k2.metric(t("Пол", "Еден"), f"{surf['floor']:.1f} м²")
    k3.metric(t("Потолок", "Төбе"), f"{surf['ceil']:.1f} м²")
    keys = [m[0] for m in MATERIALS]
    chosen = st.multiselect(t("Что считаем", "Нені есептейміз"), keys, default=["paint", "laminate", "drywall"],
                            format_func=lambda k: t(*[m[1:3] for m in MATERIALS if m[0] == k][0]))
    rows = []
    for key, ru, kk, sf, cover, waste, u_ru, u_kk, price in MATERIALS:
        if key in chosen:
            rows.append({"name": t(ru, kk), "qty": math.ceil(surf[sf] * waste / cover), "unit": t(u_ru, u_kk), "price": float(price)})
    if not rows:
        st.info(t("Выберите хотя бы один материал.", "Кемінде бір материал таңдаңыз."))
        return
    table = st.data_editor(pd.DataFrame(rows), hide_index=True, use_container_width=True, disabled=["name", "qty", "unit"], key="mat_ed",
                           column_config={"name": t("Материал", "Материал"), "qty": t("Количество", "Саны"), "unit": t("Ед.", "Бірлік"),
                                          "price": st.column_config.NumberColumn(t("Цена за ед., ₸", "Бірлік бағасы, ₸"), min_value=0.0, step=100.0)})
    costs = (table["qty"] * table["price"]).tolist()
    st.metric(t("Итого", "Барлығы"), f"{fmt(sum(costs))} ₸")
    fig = go.Figure(go.Pie(labels=table["name"], values=costs, hole=0.55, marker=dict(colors=PALETTE, line=dict(color="#fff", width=2)), sort=False))
    fig.update_layout(title=t("Из чего складывается сумма", "Сома неден тұрады"))
    show_fig(fig, 320)
    st.caption(t("Запас: краска 10%, плитка 10%, ламинат 7%, обои 15%. Цены условные, замените на цены вашего магазина.",
                 "Қор: бояу 10%, плитка 10%, ламинат 7%, тұсқағаз 15%. Бағалар шартты, өз дүкеніңіздің бағасына ауыстырыңыз."))


def new_question():
    scale = random.choice([50, 100, 200, 500])
    real = random.choice([2.5, 3, 3.5, 4, 4.5, 5, 6, 7.5, 9, 12, 15, 20])
    st.session_state.q = {"scale": scale, "real": real, "mode": random.choice(["real", "draw"])}


def q_answer(q):
    return q["real"] if q["mode"] == "real" else round(q["real"] * 100 / q["scale"], 2)


def check_answer():
    ss = st.session_state
    q, u = ss.q, ss.q_input
    ans = q_answer(q)
    ok = abs(u - ans) <= max(abs(ans) * 0.01, 0.02)
    ss.q_total += 1
    if ok:
        ss.q_score += 1
        ss.q_streak += 1
        ss.q_best = max(ss.q_best, ss.q_streak)
        ss.q_msg = ("ok", t("Верно!", "Дұрыс!"))
        ss.q_celebrate = ss.q_streak % 5 == 0
    else:
        ss.q_streak = 0
        ss.q_msg = ("bad", t(f"Не совсем. Правильный ответ: {ans:g}", f"Дәл емес. Дұрыс жауап: {ans:g}"))
    new_question()


def page_tools():
    ss = st.session_state
    page_head("🧮", t("Масштаб и тренажёр", "Масштаб және жаттығу"),
              t("Переводи размеры между чертежом и реальностью, а потом проверь себя в тренажёре.",
                "Өлшемдерді сызба мен шынайы өмір арасында аудар, содан кейін жаттықтырғышта өзіңді тексер."))
    scales = {"1:50": 50, "1:100": 100, "1:125": 125, "1:200": 200, "1:250": 250, "1:500": 500, "1:1000": 1000}
    tabs = st.tabs([t("Масштаб", "Масштаб"), t("Тренажёр", "Жаттықтырғыш"), t("Единицы и площадь", "Бірліктер және аудан")])
    with tabs[0]:
        c1, c2 = st.columns(2)
        sc = c1.selectbox(t("Масштаб чертежа", "Сызба масштабы"), list(scales))
        dv = c2.number_input(t("Размер на чертеже, см", "Сызбадағы өлшем, см"), 0.0, 10000.0, 5.0, 0.1)
        real = dv * scales[sc]
        a, b = st.columns(2)
        a.metric(t("В реальности, м", "Шынайы өлшем, м"), f"{real / 100:.2f}")
        b.metric(t("В реальности, см", "Шынайы өлшем, см"), f"{real:.0f}")
        st.divider()
        d1, d2, d3 = st.columns(3)
        s_from = d1.selectbox(t("Исходный масштаб", "Бастапқы масштаб"), list(scales), index=2)
        s_to = d2.selectbox(t("Новый масштаб", "Жаңа масштаб"), list(scales), index=1)
        ln = d3.number_input(t("Длина, см", "Ұзындығы, см"), 0.0, 10000.0, 5.0, 0.1)
        st.metric(t("Размер в новом масштабе, см", "Жаңа масштабтағы өлшем, см"), f"{ln * scales[s_from] / scales[s_to]:.2f}")
    with tabs[1]:
        for k, v in (("q_score", 0), ("q_total", 0), ("q_streak", 0), ("q_best", 0)):
            ss.setdefault(k, v)
        if "q" not in ss:
            new_question()
        if ss.pop("q_celebrate", False):
            st.balloons()
        m = st.columns(3)
        m[0].metric(t("Верных ответов", "Дұрыс жауаптар"), f"{ss.q_score} / {ss.q_total}")
        m[1].metric(t("Серия", "Серия"), ss.q_streak)
        m[2].metric(t("Лучшая серия", "Ең жақсы серия"), ss.q_best)
        if ss.get("q_msg"):
            (st.success if ss.q_msg[0] == "ok" else st.warning)(ss.q_msg[1])
        q = ss.q
        if q["mode"] == "real":
            text = t(f"На чертеже 1:{q['scale']} отрезок {round(q['real'] * 100 / q['scale'], 2):g} см. Сколько это метров в реальности?",
                     f"1:{q['scale']} сызбада кесінді {round(q['real'] * 100 / q['scale'], 2):g} см. Шынайы өмірде бұл неше метр?")
        else:
            text = t(f"Комната длиной {q['real']:g} м. Сколько сантиметров займёт отрезок на чертеже 1:{q['scale']}?",
                     f"Бөлме ұзындығы {q['real']:g} м. 1:{q['scale']} сызбада кесінді неше сантиметр болады?")
        md(f'<div class="pw-card"><div class="pw-b">{esc(text)}</div></div>')
        with st.form("trainer", clear_on_submit=True):
            st.number_input(t("Твой ответ", "Жауабың"), min_value=0.0, step=0.01, format="%.2f", key="q_input")
            st.form_submit_button(t("Проверить", "Тексеру"), on_click=check_answer)
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(t("Единицы", "Бірліктер"))
            uv = st.number_input(t("Значение", "Мәні"), 0.0, 1e9, 100.0, 1.0)
            opts = [t("Метры в сантиметры", "Метрден сантиметрге"), t("Сантиметры в метры", "Сантиметрден метрге"),
                    t("Сантиметры в миллиметры", "Сантиметрден миллиметрге"), t("Миллиметры в сантиметры", "Миллиметрден сантиметрге"),
                    t("Метры в миллиметры", "Метрден миллиметрге"), t("Миллиметры в метры", "Миллиметрден метрге")]
            ut = st.selectbox(t("Перевод", "Аудару түрі"), opts)
            factors = [100, 0.01, 10, 0.1, 1000, 0.001]
            st.metric(t("Результат", "Нәтиже"), f"{uv * factors[opts.index(ut)]:g}")
        with c2:
            st.subheader(t("Площадь", "Аудан"))
            a = st.number_input(t("Длина, м", "Ұзындығы, м"), 0.0, 1e4, 5.0, 0.1, key="area_l")
            b = st.number_input(t("Ширина, м", "Ені, м"), 0.0, 1e4, 4.0, 0.1, key="area_w")
            st.metric(t("Площадь прямоугольника", "Тіктөртбұрыш ауданы"), f"{a * b:.2f} м²")


def show_analysis(result):
    st.subheader(t("Результат анализа", "Талдау нәтижесі"))
    rooms = [r for r in safe_list(result.get("rooms")) if isinstance(r, dict)]
    problems = safe_list(result.get("problems"))
    recs = safe_list(result.get("recommendations"))
    scores = result.get("scores") if isinstance(result.get("scores"), dict) else {}
    keys = ["zoning", "circulation", "light", "ergonomics", "compactness"]
    names = [t("Зонирование", "Аймақтау"), t("Проходы", "Өткелдер"), t("Свет", "Жарық"), t("Эргономика", "Эргономика"), t("Компактность", "Ықшамдылық")]
    vals = []
    for k in keys:
        try:
            vals.append(max(0.0, min(10.0, float(scores.get(k, 0)))))
        except (TypeError, ValueError):
            vals.append(0.0)
    left, right = st.columns([1, 1])
    with left:
        if any(vals):
            fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself", line=dict(color=BLUE, width=3), fillcolor="rgba(29,111,184,.22)"))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 10], tickvals=[2, 4, 6, 8, 10]), bgcolor="rgba(255,255,255,.6)"), showlegend=False,
                              title=t("Оценки плана, 0–10", "Жоспар бағасы, 0–10"))
            show_fig(fig, 340)
    with right:
        a, b, c = st.columns(3)
        a.metric(t("Помещений", "Бөлме"), len(rooms))
        b.metric(t("Проблем", "Кемшілік"), len(problems))
        c.metric(t("Рекомендаций", "Ұсыныс"), len(recs))
        md(f'<div class="pw-card"><div class="pw-k">{esc(t("Общая характеристика", "Жалпы сипаттама"))}</div><div>{esc(safe_text(result.get("summary")))}</div></div>')
    apartment = result.get("apartment", {})
    if isinstance(apartment, dict):
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [(t("Тип здания", "Ғимарат түрі"), "building_type"), (t("Общая площадь", "Жалпы аудан"), "total_area"),
                                           (t("Этажей", "Қабат"), "floors"), (t("Описание", "Сипаттама"), "description")]):
            with col:
                md(f'<div class="pw-card"><div class="pw-k">{esc(label)}</div><div class="pw-b">{esc(safe_text(apartment.get(key)))}</div></div>')
    if rooms:
        st.dataframe(pd.DataFrame([{t("Помещение", "Бөлме"): safe_text(r.get("name")), t("Зона", "Аймақ"): safe_text(r.get("zone")),
                                    t("Площадь", "Ауданы"): safe_text(r.get("area")), t("Описание", "Сипаттама"): safe_text(r.get("description"))} for r in rooms]),
                     use_container_width=True, hide_index=True)
    conns = safe_list(result.get("connections"))
    if conns:
        st.subheader(t("Связи между помещениями", "Бөлмелер байланысы"))
        for c in conns:
            st.markdown(f"- {safe_text(c)}")
    st.subheader(t("Проблемы", "Кемшіліктер"))
    if problems:
        for p in problems:
            if isinstance(p, dict):
                md(f'<div class="pw-card"><span class="pw-sev {sev_class(p.get("severity"))}">{esc(safe_text(p.get("severity")))}</span>'
                   f'<div class="pw-b" style="margin-top:8px">{esc(safe_text(p.get("issue")))}</div><div>{esc(safe_text(p.get("advice")))}</div></div>')
            else:
                st.markdown(f"- {safe_text(p)}")
    else:
        st.success(t("Явных проблем не выявлено.", "Айқын кемшіліктер табылмады."))
    st.subheader(t("Рекомендации", "Ұсыныстар"))
    for r in recs:
        md(f'<div class="pw-note">{esc(safe_text(r))}</div>')
    d1, d2 = st.columns([3, 1])
    d1.download_button(t("Скачать отчёт (.md)", "Есепті жүктеу (.md)"), to_md(result).encode("utf-8"), "planwise_report.md", "text/markdown", use_container_width=True)
    if d2.button(t("Сбросить", "Тазарту"), use_container_width=True):
        st.session_state.pop("plan_result", None)
        st.rerun()


def page_analysis():
    ss = st.session_state
    page_head("🔍", t("Анализ плана (ИИ)", "Жоспарды талдау (ЖИ)"),
              t("Загрузи чертёж или планировку. ИИ найдёт комнаты, связи и проблемы и поставит оценки по пяти критериям.",
                "Сызбаны немесе жоспарды жүкте. ЖИ бөлмелерді, байланыстар мен кемшіліктерді тауып, бес критерий бойынша баға қояды."))
    up = st.file_uploader(t("План (изображение или PDF)", "Жоспар (сурет немесе PDF)"), type=["jpg", "jpeg", "png", "pdf"])
    ss.setdefault("plan_req", "")
    f1, f2, f3 = st.columns(3)
    f1.button(t("Фокус: зонирование и проходы", "Бағыт: аймақтау және өткелдер"), on_click=set_state, args=("plan_req", t(
        "Особое внимание удели разделению приватной и общественной зон, ширине и логике проходов, связям между помещениями и местам хранения.",
        "Жеке және қоғамдық аймақтардың бөлінуіне, өткелдердің кеңдігі мен логикасына, бөлмелер байланысына және сақтау орындарына назар аудар.")), use_container_width=True)
    f2.button(t("Фокус: свет и эргономика", "Бағыт: жарық және эргономика"), on_click=set_state, args=("plan_req", t(
        "Оцени естественное освещение, ориентацию окон, удобство расстановки мебели и эргономику ключевых узлов.",
        "Табиғи жарықты, терезе бағытын, жиһаз орналасуын және негізгі түйіндер эргономикасын бағала.")), use_container_width=True)
    f3.button(t("Очистить требования", "Талаптарды тазарту"), on_click=set_state, args=("plan_req", ""), use_container_width=True)
    req = st.text_area(t("Дополнительные требования", "Қосымша талаптар"), key="plan_req", height=90)
    improve = st.checkbox(t("Улучшить контраст перед анализом (CLAHE)", "Талдау алдында контрастты жақсарту (CLAHE)"), value=True)
    if up:
        img = load_image(up)
        if img is not None:
            orig = image_to_bytes(img)
            enh = enhance_cached(orig)
            if improve:
                a, b = st.columns(2)
                a.image(img, caption=t("Исходный", "Бастапқы"), use_container_width=True)
                b.image(enh, caption=t("После CLAHE", "CLAHE-тен кейін"), use_container_width=True)
            else:
                st.image(img, use_container_width=True)
            if st.button(t("Начать анализ", "Талдауды бастау"), type="primary", use_container_width=True):
                with st.spinner(t("ИИ анализирует план...", "ЖИ жоспарды талдап жатыр...")):
                    ans = generate_answer(PLAN_PROMPT + "\n\nДополнительные требования пользователя:\n" + (req.strip() or "Не указаны."),
                                          enh if improve else orig, max_tokens=12000, thinking_level="HIGH")
                    if ans:
                        try:
                            ss.plan_result = extract_json(ans)
                        except Exception as error:
                            st.error(f"{t('Не удалось обработать ответ', 'Жауапты өңдеу мүмкін болмады')}: {error}")
                            st.text_area(t("Ответ ИИ", "ЖИ жауабы"), ans, height=260)
    if ss.get("plan_result"):
        st.divider()
        show_analysis(ss.plan_result)


def page_ideas():
    ss = st.session_state
    page_head("💡", t("Генератор идей", "Идеялар генераторы"),
              t("Выбери стиль: сайт покажет палитру и материалы. Дальше ИИ придумает концепцию, а потом нарисует эскиз.",
                "Стильді таңда: сайт палитра мен материалдарды көрсетеді. Содан кейін ЖИ тұжырымдама ойлап, нобай салады."))
    c1, c2 = st.columns(2)
    ptype = c1.selectbox(t("Тип проекта", "Жоба түрі"), list(range(len(IDEA_TYPES))), format_func=lambda i: t(*IDEA_TYPES[i]))
    place = c2.text_input(t("Место", "Орналасқан жері"), value=t(*city_info(ss.proj_city)[:2]))
    si = st.selectbox(t("Архитектурный стиль", "Сәулет стилі"), list(range(len(STYLES))), format_func=lambda i: t(STYLES[i][0], STYLES[i][1]))
    style = STYLES[si]
    sw = "".join(f'<span class="pw-sw" style="background:{c}" title="{c}"></span>' for c in style[2])
    md(f'<div class="pw-card"><div class="pw-k">{esc(t("Палитра стиля", "Стиль палитрасы"))}</div><div>{sw}</div>'
       f'<div style="margin-top:10px"><span class="pw-k">{esc(t("Типичные материалы", "Әдеттегі материалдар"))}: </span>{esc(t(style[3], style[4]))}</div></div>')
    ss.setdefault("idea_purpose", "")
    st.button(t("Акцент на макет и объёмную композицию", "Макет пен көлемдік композицияға екпін"), on_click=set_state, args=("idea_purpose", t(
        "Сделай акцент на выразительной объёмно-пространственной композиции, членении объёмов, светотени и деталях для физического макета.",
        "Көлемдік-кеңістіктік композицияға, көлемдердің бөлінуіне, жарық пен көлеңкеге және физикалық макет бөлшектеріне екпін бер.")))
    purpose = st.text_area(t("Назначение и идея", "Мақсаты мен идеясы"), key="idea_purpose", height=90,
                           placeholder=t("Функция здания, аудитория, главная мысль", "Ғимарат қызметі, аудитория, негізгі ой"))
    if st.button(t("Придумать концепцию", "Тұжырымдама ойлап табу"), type="primary", use_container_width=True):
        prompt = f"""
Ты опытный архитектор и специалист по концептуальному проектированию. Разработай архитектурную концепцию.
Тип проекта: {IDEA_TYPES[ptype][0]}; расположение: {place or "не указано"}; стиль: {style[0]}
Палитра стиля (hex): {", ".join(style[2])}; типичные материалы: {style[3]}
Назначение и идея: {purpose or "предложи самостоятельно"}

Структура ответа: 1) название концепции; 2) основная идея; 3) образ и форма здания; 4) функциональное зонирование;
5) материалы фасада; 6) цветовая палитра (на основе палитры стиля); 7) естественное освещение; 8) ландшафт;
9) особенности архитектуры; 10) элементы для архитектурного макета.
"""
        with st.spinner(t("Разрабатываю концепцию...", "Тұжырымдама әзірленіп жатыр...")):
            ans = generate_answer(prompt, max_tokens=6000)
            if ans:
                ss.idea_result = ans
                ss.pop("idea_image", None)
    if ss.get("idea_result"):
        st.markdown(ss.idea_result)
        b1, b2 = st.columns(2)
        if b1.button(t("Нарисовать эскиз", "Нобай салу"), use_container_width=True):
            vp = (f"Architectural concept sketch and clean exterior visualization. Project type: {IDEA_TYPES[ptype][0]}. Style: {style[0]}. "
                  f"Color palette: {', '.join(style[2])}. Location context: {place or 'natural daylight environment'}. "
                  f"Concept details: {purpose or ss.idea_result[:400]}. Clear proportions, realistic materials, natural lighting, no text.")
            with st.spinner(t("Рисую эскиз...", "Нобай салып жатырмын...")):
                img = generate_concept_image(vp)
                if img is not None:
                    ss.idea_image = img
        b2.download_button(t("Скачать концепцию (.md)", "Тұжырымдаманы жүктеу (.md)"),
                           make_text_md(t("Архитектурная концепция", "Сәулеттік тұжырымдама"), f"{t(*IDEA_TYPES[ptype])}, {t(style[0], style[1])}", ss.idea_result).encode("utf-8"),
                           "planwise_concept.md", "text/markdown", use_container_width=True)
        if ss.get("idea_image") is not None:
            st.image(ss.idea_image, use_container_width=True, caption=t("Иллюстративный эскиз, созданный ИИ", "ЖИ жасаған иллюстрациялық нобай"))


def page_chat():
    ss = st.session_state
    page_head("💬", t("ИИ-архитектор", "ЖИ-сәулетші"),
              t("Короткие вопросы про композицию, материалы фасада и оформление чертежей.",
                "Композиция, қасбет материалдары және сызба рәсімдеу туралы қысқа сұрақтар."))
    ss.setdefault("chat", [])
    quick = [
        (t("Разбор планировки", "Жоспарды талдау"), t("На какие критерии опираться при разборе планировки жилого дома или квартиры?", "Тұрғын үй немесе пәтер жоспарын талдағанда қандай критерийлерге сүйену керек?")),
        (t("Материалы фасада", "Қасбет материалдары"), t("Как подобрать материалы фасада с учётом климата, долговечности и стиля?", "Климатты, төзімділікті және стильді ескеріп қасбет материалын қалай таңдауға болады?")),
        (t("Композиция и макет", "Композиция және макет"), t("Какие приёмы помогают выстроить выразительную композицию в архитектурном макете?", "Сәулеттік макетте айқын композиция құруға қандай тәсілдер көмектеседі?")),
        (t("Экспликация", "Экспликация"), t("Что должно входить в экспликацию помещений и как оформить чертёж?", "Бөлмелер экспликациясына не кіреді және сызбаны қалай рәсімдейді?")),
    ]
    cols = st.columns(4)
    for i, (label, q) in enumerate(quick):
        cols[i].button(label, key=f"qq_{i}", on_click=lambda text=q: ss.chat.append({"role": "user", "content": text}), use_container_width=True)
    if st.button(t("Очистить переписку", "Хат алмасуды тазарту")):
        ss.chat = []
        st.rerun()
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if ss.chat and ss.chat[-1]["role"] == "user":
        history = "\n\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in ss.chat[-6:])
        prompt = ("Ты профессиональный ИИ-архитектор и консультант для студентов и начинающих архитекторов. "
                  "Отвечай понятно и структурированно, без выдуманных нормативов.\n\n" + history)
        with st.chat_message("assistant"):
            with st.spinner(t("ИИ готовит ответ...", "ЖИ жауап дайындап жатыр...")):
                ans = generate_answer(prompt, max_tokens=3000)
                if ans:
                    st.markdown(ans)
                    ss.chat.append({"role": "assistant", "content": ans})
    text = st.chat_input(t("Напишите вопрос...", "Сұрағыңызды жазыңыз..."))
    if text:
        ss.chat.append({"role": "user", "content": text})
        st.rerun()


# =====================================================
# 7. ЗАПУСК
# =====================================================

PAGES = {
    "home": page_home, "planner": page_planner, "budget": page_budget, "sun": page_sun, "materials": page_materials,
    "tools": page_tools, "analysis": page_analysis, "ideas": page_ideas, "chat": page_chat,
}

st.markdown(CSS, unsafe_allow_html=True)
sidebar()
PAGES.get(st.session_state.page, page_home)()
st.divider()
md(f'<div style="text-align:center;font-size:13px;color:#5A6F82"><b style="color:#0A2540">PLANWISE AI</b> '
   f'{esc(t("помощник в проектировании", "жобалаудағы көмекші"))}. Archmind team</div>')
