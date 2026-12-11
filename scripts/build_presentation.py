"""Generate the advisor presentation: docs/presentation/apresentacao_orientadora.pptx.

Usage: python scripts/build_presentation.py

Numbers come from docs/report/results/*.json and figures from docs/report/figures/, so the
deck can be regenerated after a new Colab run. Diagrams are native PowerPoint shapes.
"""

import io
import json
from pathlib import Path

from PIL import Image, ImageOps
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "docs" / "report"
OUT = ROOT / "docs" / "presentation" / "apresentacao_orientadora.pptx"

# Theme: main #CC1964 for "trained / decision" and structure, secondary #FFC003 for
# highlights (always with dark text, since white on yellow is unreadable), grey for "frozen / fixed".
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x64, 0x72)
ACCENT = RGBColor(0xCC, 0x19, 0x64)
ACCENT_LIGHT = RGBColor(0xFB, 0xE8, 0xF0)
SECONDARY = RGBColor(0xFF, 0xC0, 0x03)
SECONDARY_LIGHT = RGBColor(0xFF, 0xF4, 0xD1)
FROZEN = RGBColor(0x6B, 0x72, 0x80)
FROZEN_LIGHT = RGBColor(0xEE, 0xF0, 0xF3)
LINE = RGBColor(0xC9, 0xCE, 0xD6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

ARCH_NAMES = {"resnet50": "ResNet-50", "mobilenet_v2": "MobileNetV2",
              "efficientnet_b0": "EfficientNet-B0", "mobilenetv4": "MobileNetV4"}

WORKS = [  # folder, title, artist, year, reference photo
    ("escultura_para_o_rio", "Escultura para o Rio", "Waltércio Caldas", 1997, "Escultura_para_O_Rio.png"),
    ("o_passante", "O Passante", "José Resende", 1996, "O_passante.jpg"),
    ("retangulo_vazado", "Retângulo Vazado", "Franz Weissmann", 1996, "Retangulo_Vazado.jpg"),
    ("sem_titulo_amilcar_de_castro", "Sem título", "Amilcar de Castro", 1996, "Sem_titulo_Amilcar_de_Castro.jpg"),
]


# --------------------------------------------------------------------------- helpers
def style_text(run, size, color=INK, bold=False, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic


def text_box(slide, x, y, w, h, paragraphs, size=18, color=INK, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, spacing=6):
    """paragraphs: list of str, or list of (str, dict(bold=, color=, size=, italic=))."""
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Inches(0.05)
    for index, item in enumerate(paragraphs):
        text, options = (item, {}) if isinstance(item, str) else item
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(spacing)
        run = paragraph.add_run()
        run.text = text
        style_text(run, options.get("size", size), options.get("color", color),
                   options.get("bold", False), options.get("italic", False))
    return box


def bullets(slide, x, y, w, h, items, size=20):
    """items: list of (bold lead, rest) pairs or plain strings, shown with a dash marker."""
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        lead, rest = item if isinstance(item, tuple) else ("", item)
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(12)
        marker = paragraph.add_run()
        marker.text = "—  "
        style_text(marker, size, ACCENT, bold=True)
        if lead:
            run = paragraph.add_run()
            run.text = lead + " "
            style_text(run, size, INK, bold=True)
        run = paragraph.add_run()
        run.text = rest
        style_text(run, size, INK)
    return box


def node(slide, x, y, w, h, title, subtitle=None, fill=WHITE, border=ACCENT, title_color=INK,
         title_size=16, subtitle_size=12, shape=MSO_SHAPE.ROUNDED_RECTANGLE, bold=True):
    box = slide.shapes.add_shape(shape, x, y, w, h)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        box.adjustments[0] = 0.12
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = border
    box.line.width = Pt(1.5)
    box.shadow.inherit = False
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("margin_left", "margin_right"):
        setattr(frame, side, Inches(0.06))
    frame.margin_top = frame.margin_bottom = Inches(0.04)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = title
    style_text(run, title_size, title_color, bold=bold)
    if subtitle:
        paragraph = frame.add_paragraph()
        paragraph.alignment = PP_ALIGN.CENTER
        paragraph.space_before = Pt(3)
        run = paragraph.add_run()
        run.text = subtitle
        style_text(run, subtitle_size, MUTED)
    return box


def arrow(slide, x1, y1, x2, y2, color=MUTED, kind=MSO_CONNECTOR.STRAIGHT, width=1.75):
    connector = slide.shapes.add_connector(kind, x1, y1, x2, y2)
    connector.line.color.rgb = color
    connector.line.width = Pt(width)
    line = connector.line._get_or_add_ln()
    tail = line.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    line.append(tail)
    return connector


def title(slide, text, kicker=None):
    if kicker:
        text_box(slide, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), [kicker.upper()],
                 size=12, color=ACCENT)
    text_box(slide, Inches(0.6), Inches(0.62), Inches(12.1), Inches(0.9), [text], size=30)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.42), Inches(0.9), Emu(38100))
    bar.fill.solid()
    bar.fill.fore_color.rgb = SECONDARY
    bar.line.fill.background()


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def footer(slide, number):
    text_box(slide, Inches(0.6), Inches(7.0), Inches(9), Inches(0.3),
             ["Arte pública e visão computacional · IT 2026/2027"], size=10, color=MUTED)
    text_box(slide, Inches(11.9), Inches(7.0), Inches(0.85), Inches(0.3), [str(number)],
             size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, path, x, y, w=None, h=None, crop_box=None, max_side=1400):
    """Insert an image, rotated per EXIF and downscaled so the deck stays small."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if crop_box:
            image = image.crop(crop_box)
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=85)
    buffer.seek(0)
    return slide.shapes.add_picture(buffer, x, y, w, h)


def cover_picture(slide, path, x, y, w, h):
    """Fill a w x h box with the image, cropping the excess (like CSS object-fit: cover)."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    target = w / h
    width, height = image.size
    if width / height > target:
        new_width = int(height * target)
        left = (width - new_width) // 2
        box = (left, 0, left + new_width, height)
    else:
        new_height = int(width / target)
        top = (height - new_height) // 2
        box = (0, top, width, top + new_height)
    return picture(slide, path, x, y, w, h, crop_box=box, max_side=900)


def content_bbox(path, min_fill=0.0):
    """Bounding box of the non-white content of a figure.

    With min_fill, keep only rows where at least that share of the content width is
    non-white, which drops sparse text such as a figure's own caption.
    """
    with Image.open(path) as image:
        mask = image.convert("L").point(lambda value: 255 if value < 245 else 0)
    left, top, right, bottom = mask.getbbox()
    if min_fill:
        width = right - left
        rows = [y for y in range(top, bottom)
                if sum(1 for x in range(left, right, 4) if mask.getpixel((x, y))) * 4 >= min_fill * width]
        mask_cols = mask.crop((left, rows[0], right, rows[-1] + 1)).getbbox()
        return (left + mask_cols[0], rows[0], left + mask_cols[2], rows[-1] + 1)
    return left, top, right, bottom


def pct(value, sign=True):
    text = "100" if value >= 0.9995 else f"{value * 100:.1f}".replace(".", ",")
    return text + ("%" if sign else "")


def num(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


# --------------------------------------------------------------------------- data
results = json.loads((REPORT / "results" / "results.json").read_text())
summary = {row["arch"]: row for row in json.loads((REPORT / "results" / "summary.json").read_text())}
counts = results["dataset"]["images_per_class"]
total_images = results["dataset"]["total_images"]
predictions = [p for run in results["runs"] for p in run["predictions"]]
correct = sum(p["true"] == p["predicted"] for p in predictions)
final_loss = {arch: sum(r["history"][-1]["val_loss"] for r in results["runs"] if r["arch"] == arch) / 3
              for arch in ARCH_NAMES}
config = results["config"]

presentation = Presentation()
presentation.slide_width = Inches(13.333)
presentation.slide_height = Inches(7.5)
BLANK = presentation.slide_layouts[6]


def new_slide(number=None):
    slide = presentation.slides.add_slide(BLANK)
    if number:
        footer(slide, number)
    return slide


# --------------------------------------------------------------------------- 1 title
slide = new_slide()
photo_w = Inches(13.333 / 4)
for index, work in enumerate(WORKS):
    cover_picture(slide, ROOT / "data" / "raw" / work[0] / work[4], photo_w * index, 0, photo_w, Inches(3.3))
text_box(slide, Inches(0.7), Inches(3.65), Inches(12), Inches(0.4),
         ["INICIAÇÃO TECNOLÓGICA · RELATO DE ANDAMENTO"], size=13, color=ACCENT)
text_box(slide, Inches(0.7), Inches(4.0), Inches(12), Inches(1.4),
         ["Visão computacional aplicada à memória da arte pública: reconhecimento de obras "
          "por meio de CNNs via dispositivos móveis"], size=30)
text_box(slide, Inches(0.7), Inches(5.6), Inches(12), Inches(1.2), [
    ("João Victor Vidal Barbosa", {"bold": True, "size": 18}),
    ("Orientadora: Profa. Aline Rayane de Souza Oliveira", {"size": 16, "color": MUTED}),
    ("Programa Institucional de Iniciação Tecnológica 2026/2027 · Universidade Presbiteriana Mackenzie",
     {"size": 14, "color": MUTED}),
], spacing=2)
notes(slide, "Apresentar o projeto e o objetivo desta conversa: mostrar o que foi feito até agora, "
             "como os dados percorrem o processo e por que cada decisão foi tomada. As fotos no topo "
             "são as quatro obras do conjunto de dados.")

# --------------------------------------------------------------------------- 2 objective
slide = new_slide(2)
title(slide, "Reconhecer qual obra aparece em uma foto tirada no celular", "Objetivo")
bullets(slide, Inches(0.6), Inches(1.9), Inches(7.2), Inches(4.5), [
    ("Contexto:", "esculturas públicas são objetos fixos e únicos, fotografados de muitos ângulos e sob luz variável."),
    ("Aplicação:", "o visitante aponta o celular para a obra e recebe informações sobre ela."),
    ("Desafio:", "há poucas fotos de cada obra, o que impede treinar uma rede do zero."),
], size=20)
node(slide, Inches(8.3), Inches(2.0), Inches(4.4), Inches(1.9), "Pergunta 1",
     "Uma rede pré-treinada reconhece estas obras a partir de poucas fotos?",
     fill=ACCENT_LIGHT, title_size=18, subtitle_size=16)
node(slide, Inches(8.3), Inches(4.2), Inches(4.4), Inches(1.9), "Pergunta 2",
     "Qual rede usar, considerando que o destino é um celular?",
     fill=ACCENT_LIGHT, title_size=18, subtitle_size=16)
notes(slide, "O reconhecimento aqui é de instâncias: cada classe é uma obra específica, não uma "
             "categoria. As duas perguntas guiam o resto da apresentação: primeiro, se a abordagem "
             "funciona; depois, qual rede escolher para um aplicativo de celular.")

# --------------------------------------------------------------------------- 3 pipeline diagram
slide = new_slide(3)
title(slide, "Seis etapas, da pasta compartilhada à escolha da rede", "Visão geral")
stages = [
    ("Google Drive", "199 arquivos sem rótulo", FROZEN_LIGHT, FROZEN),
    ("Curadoria e rotulagem", "duplicatas e arquivos inadequados removidos", WHITE, ACCENT),
    ("Conjunto rotulado", f"{total_images} fotos em 4 pastas, uma por obra", WHITE, ACCENT),
    ("Treino", "rede pré-treinada + nova camada", WHITE, ACCENT),
    ("Avaliação", "3 divisões treino/validação", WHITE, ACCENT),
    ("Comparação", "4 redes: acurácia, tamanho e velocidade", SECONDARY_LIGHT, SECONDARY),
]
box_w, box_h, gap = Inches(1.75), Inches(1.55), Inches(0.36)
left = Inches(0.6)
top = Inches(2.55)
for index, (name, detail, fill, border) in enumerate(stages):
    x = left + (box_w + gap) * index
    node(slide, x, top, box_w, box_h, name, detail, fill=fill, border=border, title_size=16, subtitle_size=12)
    text_box(slide, x, top - Inches(0.45), box_w, Inches(0.35), [f"{index + 1}"], size=14,
             color=ACCENT, align=PP_ALIGN.CENTER)
    if index < len(stages) - 1:
        arrow(slide, x + box_w + Inches(0.03), top + box_h / 2, x + box_w + gap - Inches(0.03), top + box_h / 2)
why = [
    "Acesso por ambiente em nuvem: a rede da instituição bloqueia o Google.",
    "O modelo aprende o que estiver nas fotos; recortes e placas seriam ruído.",
    "O nome da pasta é o rótulo: simples de verificar e de corrigir.",
    "Poucas fotos: reaproveitar o que a rede já sabe (ImageNet).",
    "Com 34 fotos de validação, um único sorteio é instável.",
    "A escolha considera o uso no celular, não só a acurácia.",
]
for index, reason in enumerate(why):
    x = left + (box_w + gap) * index
    text_box(slide, x, top + box_h + Inches(0.2), box_w, Inches(1.6),
             [("Por quê", {"bold": True, "size": 11, "color": ACCENT}), (reason, {"size": 12, "color": MUTED})],
             spacing=2)
notes(slide, "Esta é a visão geral. Cada etapa tem uma justificativa curta abaixo dela. "
             "Nos próximos slides detalho as etapas 1 a 3 (os dados), depois o modelo (etapa 4) "
             "e por fim a avaliação e a comparação (etapas 5 e 6).")

# --------------------------------------------------------------------------- 4 dataset
slide = new_slide(4)
title(slide, f"De 199 arquivos para {total_images} fotos de quatro obras", "Conjunto de dados")
text_box(slide, Inches(0.6), Inches(1.9), Inches(3.6), Inches(3.5), [
    ("199", {"bold": True, "size": 40, "color": INK}),
    ("arquivos na pasta do Google Drive", {"size": 15, "color": MUTED}),
    ("− 10 duplicatas exatas", {"size": 18}),
    ("− 19 inadequados", {"size": 18}),
    ("recortes de jornal, PDFs, placas, fotos sem a obra, arte de capa", {"size": 13, "color": MUTED}),
    (f"= {total_images} fotos", {"bold": True, "size": 32, "color": ACCENT}),
], spacing=4)
photo_size = Inches(1.95)
for index, (folder, name, artist, year, reference) in enumerate(WORKS):
    x = Inches(4.6) + (photo_size + Inches(0.17)) * index
    cover_picture(slide, ROOT / "data" / "raw" / folder / reference, x, Inches(1.95), photo_size, photo_size)
    text_box(slide, x, Inches(4.0), photo_size, Inches(1.9), [
        (name, {"bold": True, "size": 15}),
        (f"{artist}, {year}", {"size": 13, "color": MUTED}),
        (f"{counts[folder]} fotos", {"bold": True, "size": 18, "color": ACCENT}),
    ], spacing=2)
text_box(slide, Inches(4.6), Inches(5.75), Inches(8.2), Inches(1.0), [
    "Origem: fotos de celular de 23/04/2019, imagens de aplicativo de mensagens (2019 e 2022) e capturas de tela.",
], size=13, color=MUTED)
notes(slide, "A pasta original tinha 199 arquivos. Removi 10 duplicatas exatas e separei 19 arquivos "
             "que não são fotos das obras, como recortes de jornal e placas. Ficaram 170 fotos de quatro "
             "obras. Escultura para o Rio tem mais fotos (64); as outras têm entre 31 e 38.")

# --------------------------------------------------------------------------- 5 labelling
slide = new_slide(5)
title(slide, "Rotulagem por inspeção visual: o nome da pasta é o rótulo", "Rotulagem")
bullets(slide, Inches(0.6), Inches(1.9), Inches(7.4), Inches(4.8), [
    ("Ponto de partida:", "a pasta do Drive não tinha rótulos."),
    ("Método:", "inspecionei todas as fotos, guiado pelo horário no nome do arquivo (fotos seguidas "
                "mostram a mesma obra) e por 4 imagens de referência com o nome da obra."),
    ("Regra:", "cada obra tem uma pasta, data/raw/<obra>/; mover uma foto de pasta muda o seu rótulo."),
    ("Exclusões:", "o modelo aprende o que estiver nas imagens, então recortes, placas e fotos sem a obra ficaram de fora."),
], size=19)
node(slide, Inches(8.4), Inches(1.95), Inches(4.3), Inches(2.3), "Casos ambíguos confirmados",
     "Colunas listradas (maio/2019) = Escultura para o Rio\nBarra reta de aço = O Passante visto de perfil",
     fill=ACCENT_LIGHT, title_size=17, subtitle_size=14)
node(slide, Inches(8.4), Inches(4.5), Inches(4.3), Inches(1.9), "Metadados (EXIF)",
     "Usados só para girar as fotos do celular. Não foram usados para rotular.",
     fill=FROZEN_LIGHT, border=FROZEN, title_size=17, subtitle_size=14)
notes(slide, "A rotulagem foi manual. O horário no nome dos arquivos ajudou, porque fotos tiradas em "
             "sequência mostram a mesma obra. Dois casos não eram evidentes e foram confirmados: as "
             "colunas listradas são a Escultura para o Rio em outro momento, e a barra reta é O Passante "
             "visto de perfil. Os metadados das fotos só foram usados para corrigir a rotação.")

# --------------------------------------------------------------------------- 6 image path diagram
slide = new_slide(6)
title(slide, "O caminho de uma foto pelo modelo: só a última camada é treinada", "Como o modelo funciona")
text_box(slide, Inches(0.6), Inches(1.75), Inches(6), Inches(0.35), ["PRÉ-PROCESSAMENTO"], size=12, color=MUTED)
pre = [
    ("Foto do celular", "tamanho e orientação variados", "entrada"),
    ("Corrigir rotação", "orientação gravada no EXIF", "sem isso, fotos ficam deitadas"),
    ("Reduzir para 512 px", "lado maior", "acelera o treino; a rede só vê 224 px"),
    ("Recortar 224 × 224", "aleatório + espelho no treino; central na validação", "tamanho que as redes esperam; variação evita decorar fotos"),
    ("Normalizar", "média e desvio do ImageNet", "mesma escala usada no pré-treino"),
]
box_w, box_h, gap = Inches(2.1), Inches(1.15), Inches(0.42)
row1 = Inches(2.1)
for index, (name, detail, reason) in enumerate(pre):
    x = Inches(0.6) + (box_w + gap) * index
    node(slide, x, row1, box_w, box_h, name, detail, fill=WHITE, border=LINE, title_size=14, subtitle_size=11)
    text_box(slide, x, row1 + box_h + Inches(0.05), box_w, Inches(0.6), [reason], size=11, color=MUTED,
             align=PP_ALIGN.CENTER)
    if index < len(pre) - 1:
        arrow(slide, x + box_w + Inches(0.03), row1 + box_h / 2, x + box_w + gap - Inches(0.03), row1 + box_h / 2)

text_box(slide, Inches(0.6), Inches(4.05), Inches(6), Inches(0.35), ["MODELO"], size=12, color=MUTED)
row2 = Inches(4.45)
last_x = Inches(0.6) + (box_w + gap) * (len(pre) - 1)
model_boxes = [
    (Inches(0.6), Inches(3.4), "Rede pré-treinada (congelada)",
     "ResNet-50, MobileNetV2, EfficientNet-B0 ou MobileNetV4\ntreinada no ImageNet · não muda", FROZEN_LIGHT, FROZEN, INK),
    (Inches(4.45), Inches(2.45), "Vetor de características", "1.280 números (2.048 na ResNet-50)", WHITE, LINE, INK),
    (Inches(7.35), Inches(2.6), "Nova camada linear",
     "única parte treinada\n5.124 pesos (8.196 na ResNet-50)", ACCENT, ACCENT, WHITE),
    (Inches(10.4), Inches(2.3), "Probabilidade de cada obra", "a maior é a resposta", SECONDARY_LIGHT, SECONDARY, INK),
]
for index, (x, w, name, detail, fill, border, color) in enumerate(model_boxes):
    box = node(slide, x, row2, w, Inches(1.45), name, detail, fill=fill, border=border,
               title_color=color, title_size=15, subtitle_size=11)
    if color == WHITE:
        for paragraph in box.text_frame.paragraphs[1:]:
            for run in paragraph.runs:
                run.font.color.rgb = WHITE
    if index < len(model_boxes) - 1:
        next_x = model_boxes[index + 1][0]
        arrow(slide, x + w + Inches(0.03), row2 + Inches(0.725), next_x - Inches(0.03), row2 + Inches(0.725))
# Elbow from the end of the preprocessing row to the start of the model row.
arrow(slide, last_x + box_w / 2, row1 + box_h + Inches(0.62),
              Inches(0.6) + Inches(1.7), row2 - Inches(0.02), kind=MSO_CONNECTOR.ELBOW)
text_box(slide, Inches(0.6), Inches(6.05), Inches(12.1), Inches(0.8), [
    ("Por que congelar a rede: ", {"bold": True, "size": 13, "color": ACCENT}),
], size=13)
slide.shapes[-1].text_frame.paragraphs[0].add_run()
reason_run = slide.shapes[-1].text_frame.paragraphs[0].runs[-1]
reason_run.text = ("com 170 fotos, treinar milhões de pesos levaria a decorar as fotos de treino; treinando "
                   "só a última camada, o modelo aprende em segundos e aproveita o que a rede já sabe.")
style_text(reason_run, 13, MUTED)
notes(slide, "Este é o caminho de uma foto. Primeiro o pré-processamento: corrijo a rotação, reduzo o "
             "tamanho, recorto 224 por 224 e normalizo. No treino, o recorte é aleatório e a foto pode ser "
             "espelhada, para o modelo não decorar enquadramentos. Depois, a rede pré-treinada, que fica "
             "congelada, transforma a foto em um vetor de características. A única parte treinada é a nova "
             "camada linear, com cerca de 5 mil pesos, que transforma esse vetor na probabilidade de cada obra.")

# --------------------------------------------------------------------------- 7 why transfer learning
slide = new_slide(7)
title(slide, "Transferência de aprendizado resolve o problema de ter poucas fotos", "Decisão")
steps = [
    ("170 fotos é pouco", "Redes treinadas do zero precisam de milhares de imagens por classe."),
    ("Reaproveitar o ImageNet", "Uma rede treinada em 1,2 milhão de imagens já reconhece bordas, texturas e formas."),
    ("Congelar a rede", "Poucos pesos para ajustar: menos risco de decorar as fotos, treino em segundos, roda até sem GPU."),
]
for index, (name, detail) in enumerate(steps):
    y = Inches(1.95) + Inches(1.45) * index
    node(slide, Inches(0.6), y, Inches(0.75), Inches(0.75), str(index + 1), fill=SECONDARY, border=SECONDARY,
         title_color=INK, title_size=22, shape=MSO_SHAPE.OVAL)
    text_box(slide, Inches(1.6), y - Inches(0.05), Inches(10.5), Inches(1.2), [
        (name, {"bold": True, "size": 21}), (detail, {"size": 17, "color": MUTED})], spacing=2)
text_box(slide, Inches(0.6), Inches(6.2), Inches(12), Inches(0.6), [
    ("Custo da escolha: a rede não se adapta às obras. O ajuste fino da rede inteira fica para quando houver mais fotos.",
     {"size": 15, "italic": True, "color": MUTED})])
notes(slide, "A transferência de aprendizado foi a decisão central. Com 170 fotos não dá para treinar uma "
             "rede do zero. Aproveitei redes treinadas no ImageNet e congelei os pesos, o que reduz o "
             "risco de sobreajuste e deixa o treino muito rápido. A contrapartida é que a rede não se "
             "adapta às obras; o ajuste fino é um próximo passo quando houver mais dados.")

# --------------------------------------------------------------------------- 8 which network
slide = new_slide(8)
title(slide, "Qual rede usar? Quatro candidatas comuns ou de alto desempenho", "Escolha da rede")
text_box(slide, Inches(0.6), Inches(1.8), Inches(6.6), Inches(0.9), [
    ("Um aplicativo de celular precisa de uma rede que acerte, ocupe pouco espaço e responda rápido. "
     "Para escolher com base em dados, comparei quatro redes nas mesmas condições.", {"size": 16, "color": MUTED})])
rows = [
    ("Rede", "Ano", "Parâmetros", "Papel na comparação"),
    ("ResNet-50", "2016", "23,5 M", "referência clássica"),
    ("MobileNetV2", "2018", "2,2 M", "padrão para celulares"),
    ("EfficientNet-B0", "2019", "4,0 M", "mais precisa para o tamanho"),
    ("MobileNetV4", "2024", "8,4 M", "geração atual para celulares"),
]
table = slide.shapes.add_table(len(rows), 4, Inches(0.6), Inches(2.95), Inches(6.6), Inches(2.9)).table
for column, width in enumerate((1.75, 0.7, 1.3, 2.85)):
    table.columns[column].width = Inches(width)
for r, row in enumerate(rows):
    for c, value in enumerate(row):
        cell = table.cell(r, c)
        cell.text = value
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT if r == 0 else (WHITE if r % 2 else FROZEN_LIGHT)
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                style_text(run, 15, WHITE if r == 0 else INK, bold=(r == 0 or c == 0))
chart_data = CategoryChartData()
chart_data.categories = [ARCH_NAMES[a] for a in ARCH_NAMES]
chart_data.add_series("Tamanho do arquivo (MB)", [summary[a]["checkpoint_mb"] for a in ARCH_NAMES])
chart = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(7.6), Inches(2.3), Inches(5.2),
                               Inches(3.9), chart_data).chart
chart.has_legend = False
chart.has_title = True
chart.chart_title.text_frame.text = "Tamanho do arquivo de pesos (MB)"
style_text(chart.chart_title.text_frame.paragraphs[0].runs[0], 14, INK, bold=True)
plot = chart.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.number_format = '0.0'
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(13)
plot.data_labels.font.color.rgb = INK
series = plot.series[0]
series.format.fill.solid()
series.format.fill.fore_color.rgb = ACCENT
category_axis = chart.category_axis
category_axis.reverse_order = True
category_axis.tick_labels.font.size = Pt(13)
category_axis.format.line.color.rgb = LINE
value_axis = chart.value_axis
value_axis.visible = False
value_axis.has_major_gridlines = False
value_axis.maximum_scale = 115
text_box(slide, Inches(0.6), Inches(6.15), Inches(12), Inches(0.6), [
    ("A resposta vem dos resultados: as redes são comparadas em acurácia, tamanho e velocidade.",
     {"size": 15, "italic": True, "color": MUTED})])
notes(slide, "A pergunta prática é qual rede usar no aplicativo. Para responder com dados, escolhi quatro "
             "redes comuns ou de alto desempenho: a ResNet-50 como referência clássica, a MobileNetV2, que "
             "era a escolha inicial e é um padrão para celulares, a EfficientNet-B0 e a MobileNetV4, a geração "
             "mais recente para celulares. O gráfico mostra a diferença de tamanho: a ResNet-50 ocupa dez "
             "vezes mais que a MobileNetV2.")

# --------------------------------------------------------------------------- 9 evaluation
slide = new_slide(9)
title(slide, "As quatro redes foram avaliadas nas mesmas condições, três vezes", "Avaliação")
bullets(slide, Inches(0.6), Inches(1.9), Inches(7.2), Inches(4.9), [
    ("Divisão:", f"80% de cada obra para treino e 20% para validação ({results['runs'][0]['train_images']} e "
                 f"{results['runs'][0]['val_images']} fotos)."),
    ("Três sorteios:", "a divisão foi repetida com 3 sementes; com 34 fotos, uma foto vale 2,9 pontos percentuais."),
    ("Mesma divisão para todas:", "em cada sorteio, as quatro redes viram exatamente as mesmas fotos."),
    ("Mesma entrada:", "224 × 224 pixels para todas as redes."),
    ("Última época:", "a nota é a da época 20, não a melhor época, para não escolher usando a validação."),
], size=18)
for index, (big, small) in enumerate([("12", "execuções de treino (4 redes × 3 sorteios)"),
                                      (f"{config['epochs']}", "épocas por execução"),
                                      ("T4", "GPU no Google Colab, por não haver GPU local")]):
    y = Inches(1.95) + Inches(1.55) * index
    node(slide, Inches(8.4), y, Inches(4.3), Inches(1.3), big, small, fill=SECONDARY_LIGHT, border=SECONDARY,
         title_size=30, subtitle_size=14)
notes(slide, "Para a comparação ser justa, todas as redes foram treinadas e avaliadas nas mesmas fotos, "
             "com a mesma entrada. Como a validação tem só 34 fotos, repeti a divisão três vezes. "
             "Foram 12 execuções no Colab, em GPU.")

# --------------------------------------------------------------------------- 10 results
slide = new_slide(10)
title(slide, "Todas acertam 99–100%; o tamanho é o que separa as redes", "Resultados")
rows = [("Rede", "Acurácia média (mín–máx)", "Arquivo", "Tempo por imagem*")]
for arch in ARCH_NAMES:
    row = summary[arch]
    rows.append((ARCH_NAMES[arch],
                 f"{pct(row['final_accuracy_mean'])} ({pct(row['final_accuracy_min'], False)}–{pct(row['final_accuracy_max'], False)})",
                 f"{num(row['checkpoint_mb'])} MB", f"{num(row['inference_ms_per_image'])} ms"))
table = slide.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.9), Inches(6.3), Inches(2.6)).table
for column, width in enumerate((1.7, 2.35, 1.05, 1.2)):
    table.columns[column].width = Inches(width)
for r, row in enumerate(rows):
    for c, value in enumerate(row):
        cell = table.cell(r, c)
        cell.text = value
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT if r == 0 else (WHITE if r % 2 else FROZEN_LIGHT)
        for paragraph in cell.text_frame.paragraphs:
            for run in paragraph.runs:
                style_text(run, 13 if r == 0 else 14, WHITE if r == 0 else INK, bold=(r == 0 or c == 0))
text_box(slide, Inches(0.6), Inches(4.65), Inches(6.3), Inches(2.2), [
    (f"{correct} de {len(predictions)} respostas corretas nas 12 execuções; os 2 erros foram na mesma foto.",
     {"size": 15}),
    (f"EfficientNet-B0 e MobileNetV4 aprendem mais rápido e terminam com perda menor "
     f"({num(final_loss['efficientnet_b0'], 3)} e {num(final_loss['mobilenetv4'], 3)}, contra "
     f"{num(final_loss['resnet50'], 3)} e {num(final_loss['mobilenet_v2'], 3)}).", {"size": 15}),
    ("* medido na GPU do Colab, imagem a imagem; não prevê o tempo no celular.",
     {"size": 12, "italic": True, "color": MUTED}),
], spacing=8)
curves = REPORT / "figures" / "learning_curves.png"
with Image.open(curves) as image:
    width, height = image.size
# Left half of the figure: validation accuracy per epoch.
picture(slide, curves, Inches(7.2), Inches(1.9), w=Inches(5.6), crop_box=(0, 0, width // 2, height))
text_box(slide, Inches(7.2), Inches(5.95), Inches(5.6), Inches(0.6), [
    "Acurácia de validação por época (média e faixa dos 3 sorteios)"], size=12, color=MUTED, align=PP_ALIGN.CENTER)
notes(slide, "As quatro redes chegam a 99 ou 100 por cento. A ResNet-50 e a EfficientNet-B0 não erraram "
             "nenhuma foto; a MobileNetV2 e a MobileNetV4 erraram uma foto em um dos sorteios. Essa diferença "
             "é pequena demais para ordenar as redes. O que muda de fato é o tamanho: de 9 a 94 MB. "
             "No gráfico, as duas redes mais novas chegam alto já nas primeiras épocas.")

# --------------------------------------------------------------------------- 11 limitations
slide = new_slide(11)
title(slide, "A validação ainda é fácil demais: a acurácia é um limite superior", "Limitações")
bullets(slide, Inches(0.6), Inches(1.9), Inches(7.6), Inches(4.9), [
    ("Fotos quase idênticas:", "muitas foram tiradas em sequência; no sorteio, umas vão para o treino e "
                               "outras para a validação, então a validação vê quase a mesma foto."),
    ("Uma sessão por obra:", "quase todas as fotos de três obras vêm de um único dia e de um único celular."),
    ("Conjunto fechado:", "o modelo sempre responde uma das quatro obras; falta a classe “nenhuma obra”."),
    ("Sem teste independente:", "ainda não há fotos de outros dias, horários e ângulos."),
], size=17)
figure = REPORT / "figures" / "misclassified.png"
bbox = content_bbox(figure, min_fill=0.5)
picture(slide, figure, Inches(8.75), Inches(1.95), h=Inches(3.5), crop_box=bbox)
text_box(slide, Inches(8.5), Inches(5.55), Inches(4.3), Inches(1.3), [
    ("A única foto errada", {"bold": True, "size": 14}),
    ("Base da Escultura para o Rio, classificada como O Passante. O calçamento parecido sugere que o "
     "modelo também usa o entorno.", {"size": 13, "color": MUTED}),
], spacing=2)
notes(slide, "O resultado alto tem uma explicação: muitas fotos foram tiradas em sequência e são quase "
             "iguais, então a validação acaba vendo fotos muito parecidas com as de treino. A única foto "
             "errada é um detalhe da base, com calçamento parecido com o da praça de O Passante, o que "
             "sugere que o modelo também olha o entorno. Isso ainda é uma hipótese.")

# --------------------------------------------------------------------------- 12 conclusions
slide = new_slide(12)
title(slide, "A abordagem funciona; agora é preciso um teste mais difícil", "Conclusões e próximos passos")
node(slide, Inches(0.6), Inches(1.95), Inches(5.9), Inches(1.55), "Pergunta 1: sim",
     "Uma rede pré-treinada e congelada reconhece as quatro obras com 99–100% de acurácia.",
     fill=ACCENT_LIGHT, title_size=18, subtitle_size=15)
node(slide, Inches(0.6), Inches(3.75), Inches(5.9), Inches(2.1), "Pergunta 2: escolher pelo tamanho",
     "MobileNetV2: a menor (9,2 MB).\nEfficientNet-B0: sem erros e 16,4 MB.\nA ResNet-50 empata na acurácia, "
     "mas ocupa 94,4 MB.", fill=ACCENT_LIGHT, title_size=18, subtitle_size=15)
text_box(slide, Inches(7.0), Inches(1.9), Inches(5.8), Inches(0.4), ["PRÓXIMOS PASSOS"], size=12, color=MUTED)
next_steps = [
    "Montar um conjunto de teste com fotos novas, de outros dias e ângulos.",
    "Dividir os dados por sessão de captura, não ao acaso.",
    "Incluir mais obras e uma classe “nenhuma obra”.",
    "Exportar o modelo para o celular e medir o desempenho no aparelho.",
]
for index, step in enumerate(next_steps):
    y = Inches(2.35) + Inches(0.92) * index
    node(slide, Inches(7.0), y, Inches(0.55), Inches(0.55), str(index + 1), fill=SECONDARY, border=SECONDARY,
         title_color=INK, title_size=16, shape=MSO_SHAPE.OVAL)
    text_box(slide, Inches(7.75), y - Inches(0.02), Inches(5.0), Inches(0.85), [step], size=16)
notes(slide, "Respondendo às duas perguntas: a abordagem funciona, e como as redes empatam em acurácia, "
             "a escolha para o celular deve ser pelo tamanho; MobileNetV2 e EfficientNet-B0 são as "
             "candidatas. O passo mais importante agora é um teste mais difícil, com fotos novas, para "
             "saber como o modelo se comporta fora das fotos que já conhece.")

OUT.parent.mkdir(parents=True, exist_ok=True)
presentation.save(OUT)
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB, {len(presentation.slides)} slides)")
