"""Lay out the A1 poster using the submitted measurements."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'build/python'))
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


def build_poster(draft=False):
    font_dir = Path('/usr/share/fonts/truetype/freefont')
    for alias, filename in [
        ('PosterSerif', 'FreeSerif'), ('PosterSerifBold', 'FreeSerifBold'),
        ('PosterSerifItalic', 'FreeSerifItalic'), ('PosterSans', 'FreeSans'),
        ('PosterSansBold', 'FreeSansBold'),
    ]:
        pdfmetrics.registerFont(TTFont(alias, str(font_dir / (filename + '.ttf'))))
    pdfmetrics.registerFontFamily('PosterSerif', normal='PosterSerif',
        bold='PosterSerifBold', italic='PosterSerifItalic', boldItalic='PosterSerifBold')
    pdfmetrics.registerFontFamily('PosterSans', normal='PosterSans',
        bold='PosterSansBold', italic='PosterSans', boldItalic='PosterSansBold')

    def read(name):
        return json.loads((ROOT / name).read_text())

    model = read('results/model_preview/metrics.json' if draft else 'results/model/metrics.json')
    fpga = read('results/fpga.json')
    sim = read('results/simulation.json')
    video = sorted((r for r in sim if r['case'] == 'video'), key=lambda r: r['mode'])
    baseline, differential = video
    adaptive = {r['case']: r for r in read('results/adaptive_simulation.json')
                if r['method'] == 'adaptive'}
    policy = read('results/adaptive_policy.json')
    stress = read('vectors/video_stress/accuracy.json')
    reduction = 100 * (1 - differential['cycles'] / baseline['cycles'])
    stress_reduction = 100 * (1 - adaptive['adaptive_stress']['cycles'] / baseline['cycles'])
    width, height = 2383.94, 1683.78
    path = ROOT / 'docs' / ('draft_poster.pdf' if draft else 'poster.pdf')
    c = canvas.Canvas(str(path), pagesize=(width, height))
    c.setTitle('VGG16 on an 8 × 8 Systolic Array — Zanyi Wang')
    c.setAuthor('Zanyi Wang')
    ink = colors.HexColor('#242424')
    muted = colors.HexColor('#555555')
    accent = colors.HexColor('#7c343b')
    rule = colors.HexColor('#b5b1ae')
    left, right = 76, 1220
    lw, rw = 1038, width - right - 76

    def line(x1, top1, x2, top2, color=rule, weight=1):
        c.setStrokeColor(color)
        c.setLineWidth(weight)
        c.line(x1, height - top1, x2, height - top2)

    def text(value, x, top, size=25, font='PosterSans', color=ink, align='left'):
        value = str(value)
        length = pdfmetrics.stringWidth(value, font, size)
        assert 0 <= top <= height - 20, (value, top)
        assert (x - length if align == 'right' else x) >= 0, value
        assert (x if align == 'right' else x + length) <= width, value
        c.setFillColor(color)
        c.setFont(font, size)
        (c.drawRightString if align == 'right' else c.drawString)(x, height - top - size, value)

    def para(value, x, top, w, size=27, font='PosterSerif', color=ink, leading=None):
        style = ParagraphStyle('poster', fontName=font, fontSize=size,
            leading=leading or size * 1.24, textColor=color)
        p = Paragraph(value, style)
        _, h = p.wrap(w, height)
        assert top + h < height - 60, (value, top + h)
        p.drawOn(c, x, height - top - h)
        return top + h

    def section(title, x, top, w):
        text(title, x, top, 38, 'PosterSerifBold')
        line(x, top + 55, x + w, top + 55, ink, 1.2)

    def table(headers, rows, x, top, widths, numeric):
        total = sum(widths)
        line(x, top, x + total, top, ink, 1.6)
        offset = x
        for i, (head, w) in enumerate(zip(headers, widths)):
            text(head, offset + w - 12 if i in numeric else offset + 10,
                 top + 13, 21, 'PosterSansBold', align='right' if i in numeric else 'left')
            offset += w
        line(x, top + 51, x + total, top + 51, ink, .9)
        y = top + 63
        for row in rows:
            offset = x
            for i, (cell, w) in enumerate(zip(row, widths)):
                text(cell, offset + w - 12 if i in numeric else offset + 10,
                     y, 25, align='right' if i in numeric else 'left')
                offset += w
            y += 46
        line(x, y + 3, x + total, y + 3, ink, 1.3)
        return y + 3

    def box(x, top, w, h, label, size=23, fill=None):
        c.setStrokeColor(ink)
        c.setLineWidth(1.2)
        if fill:
            c.setFillColor(fill)
        c.rect(x, height - top - h, w, h, stroke=1, fill=bool(fill))
        lines = label.split('\n')
        for i, value in enumerate(lines):
            tw = pdfmetrics.stringWidth(value, 'PosterSans', size)
            text(value, x + (w - tw) / 2, top + (h - len(lines) * size * 1.2) / 2 + i * size * 1.2,
                 size, 'PosterSans')

    def arrow(x1, top1, x2, top2, color=ink):
        import math
        line(x1, top1, x2, top2, color, 1.4)
        angle = math.atan2(top2 - top1, x2 - x1)
        for turn in (-.48, .48):
            line(x2, top2, x2 - 9 * math.cos(angle + turn), top2 - 9 * math.sin(angle + turn), color, 1.4)

    text('ECE284 · FALL 2026', left, 42, 21, 'PosterSans', muted)
    text('Zanyi Wang', width - 76, 40, 30, 'PosterSans', align='right')
    text('Independent project' if not draft else 'DRAFT — training in progress',
         width - 76, 83, 22, color=muted, align='right')
    text('VGG16 on an 8 × 8 Systolic Array', left, 85, 72, 'PosterSerifBold')
    text('Channel tiling and differential video-frame processing', left, 177, 38, 'PosterSerifItalic', muted)
    line(left, 241, width - 76, 241, accent, 3)

    section('Channel tiling on the same 64 PEs', left, 278, lw)
    end = para('Split input and output channels into groups of eight. Accumulate all '
              'input-tile and kernel contributions in psum SRAM, then apply ReLU once.',
              left, 354, lw)
    assert end < 430
    text('One 16 × 16 weight plane', left, 449, 23)
    for row in range(2):
        for col in range(2):
            box(left + col * 103, 489 + row * 64, 103, 64, f'W{row}{col}', 25,
                colors.HexColor('#f1eceb') if row == col else None)
    arrow(left + 230, 552, left + 304, 552)
    box(left + 328, 489, 166, 128, '8 × 8\nPE array', 26)
    text('Y₀ = W₀₀X₀ + W₀₁X₁', left + 536, 498, 31, 'PosterSerif')
    text('Y₁ = W₁₀X₀ + W₁₁X₁', left + 536, 547, 31, 'PosterSerif')
    text('Sequential tiles; no extra PEs.', left + 536, 596, 23, color=muted)
    rows = []
    for index, channels in [(27, '8 → 8'), (24, '256 → 8'), (30, '8 → 512')]:
        result = next(r for r in sim if r['case'] == f'vgg_layer{index}')
        rows.append([f'features[{index}]', channels, result['passes'], f"{result['cycles']:,}"])
    table(['VGG layer', 'Channels, in → out', 'Matrix passes', 'Cycles'], rows,
          left, 651, [246, 326, 236, 230], {2, 3})
    end = para('All integer outputs match for these three trained layers. Larger layers '
               'cost more passes and SRAM traffic. ReLU(6 − 8) = 0; applying ReLU '
               'to each contribution first would give 6.', left, 872, lw, size=25)
    assert end < 970

    section('Datapath and verification', left, 992, lw)
    y = 1101
    c.setDash(6, 4)
    c.setStrokeColor(rule)
    c.rect(left + 223, height - y - 146, 556, 174, fill=0, stroke=1)
    c.setDash()
    text('Mapped corelet', left + 236, y - 24, 18, color=muted)
    for dx, w, label in [(0, 186, 'Input / weight\nSRAM'), (242, 116, 'L0'),
                         (400, 176, '8 × 8 array'), (620, 140, 'OFIFO'),
                         (812, 226, 'Psum SRAM\n+ stored Y₀')]:
        box(left + dx, y + 10, w, 62, label, 21)
    for start, finish in [(186, 242), (358, 400), (576, 620), (760, 812)]:
        arrow(left + start, y + 41, left + finish, y + 41)
    box(left + 400, y + 99, 360, 40, 'SFU: sum / ReLU / shift-add', 20)
    line(left + 916, y + 72, left + 916, y + 119, ink, 1.4)
    arrow(left + 916, y + 119, left + 760, y + 119)
    line(left + 760, y + 137, left + 961, y + 137, ink, 1.4)
    arrow(left + 961, y + 137, left + 961, y + 72)
    end = para('L0 skews the rows; OFIFO aligns the columns. Signed 24-bit psums '
               'cover the tested layers. SRAMs and the testbench controller remain outside corelet.',
               left, 1272, lw, size=24)
    assert end < 1340

    section('Four frames with five passes', right, 278, rw)
    end = para('Keep each weight plane in the PEs across the reference frame and '
               'all three deltas. The conventional baseline reuses weights too.', right, 354, rw)
    assert end < 430
    text('Y₀ = W·X₀,low + 16(W·X₀,high)', right, 445, 32, 'PosterSerif')
    text('Yᵢ = Y₀ + W·clip(Xᵢ − X₀, −8, 7)', right, 493, 32, 'PosterSerif')
    text('Two unsigned nibble passes, then three signed delta passes.', right, 544, 23, color=muted)
    chart_top = 609
    text('Controller cycles for all four frames', right, 583, 20, color=muted)
    chart_x = right + 222
    chart_w = rw - 390
    for i, (label, result, color) in enumerate([
        ('Conventional', baseline, colors.HexColor('#b9b7b4')),
        ('Differential', differential, accent),
    ]):
        top = chart_top + i * 58
        text(label, right, top + 7, 24)
        bar_w = chart_w * result['cycles'] / baseline['cycles']
        c.setFillColor(color)
        c.rect(chart_x, height - top - 40, bar_w, 36, fill=1, stroke=0)
        text(f"{result['cycles']:,}", right + rw, top + 5, 28, align='right')
    text(f'{reduction:.2f}% fewer cycles', right, 743, 34, 'PosterSerifBold', accent)
    text('8 → 5 passes per plane; 72 → 45 for the 3 × 3 kernel.', right, 790, 26, 'PosterSerif')
    end = para('Official inputs: unsigned 8-bit, [8,16,16]. Every frame has '
               '<b>max error = 0, MSE = 0, and delta saturation = 0%.</b> '
               'Cycles include memory traffic and reconstruction; host delta generation is separate.',
               right, 839, rw, size=25)
    assert end < 941

    section('Exact fallback when deltas are too large', right, 956, rw)
    end = para('The host checks each frame. If every delta fits in [−8,7], use one '
               'signed pass; otherwise use two unsigned nibble passes. One outlier '
               'sends the whole frame through the longer path.', right, 1032, rw, size=24)
    assert end < 1100
    text(f'Stress: errors {stress[2]["max_absolute_error"]} / {stress[3]["max_absolute_error"]} → 0, '
         f'with {stress_reduction:.2f}% fewer cycles.', right, 1104, 25,
         'PosterSerifBold', accent)
    labels = ['Official', 'One fallback', 'Stress', 'All three fall back']
    rows = [[label, p['fallback_frames'], p['passes_per_kernel'],
             f"{adaptive[p['name']]['cycles']:,}", 0] for label, p in zip(labels, policy)]
    table(['Input batch', 'Fallbacks', 'Passes¹', 'Cycles', 'Max error²'], rows,
          right, 1137, [330, 170, 140, 240, rw - 880], {1, 2, 3, 4})

    line(left, 1455, width - 76, 1455, accent, 2)
    text(f"{model['test_accuracy']:.2f}%", left, 1480, 53, 'PosterSerifBold')
    text('Full-model test accuracy', left, 1547, 23, 'PosterSansBold')
    text('10,000 CIFAR-10 images · 4-bit operands', left, 1585, 21, color=muted)
    text(f"{fpga['slow_fmax_mhz']:.2f} MHz", 870, 1480, 53, 'PosterSerifBold')
    text('Slow-corner Fmax', 870, 1547, 23, 'PosterSansBold')
    text('Quartus 19.1 · Cyclone IV GX', 870, 1585, 21, color=muted)
    text(f"{fpga['total_thermal_power_mw']:.2f} mW", 1598, 1480, 53, 'PosterSerifBold')
    text('Estimated corelet power', 1598, 1547, 23, 'PosterSansBold')
    text('50 MHz · 20% input activity · SRAM / host excluded', 1598, 1585, 21, color=muted)
    line(left, 1632, width - 76, 1632, rule, .8)
    text('github.com/xmz111/ece284-final-project', left, 1646, 19, color=muted)
    text('EP4CGX150DF31I7AD · vectorless power estimate', width - 76, 1646,
         19, color=muted, align='right')

    end = para(f'<b>Checks:</b> 44,184 main-regression outputs, 1,152 template outputs, '
               f'and 2,560 exhaustive MAC cases pass. Float32 recovery error: '
               f'{model["recovery_max_abs_error"]:.3g}. Target: 8 → 8, following BN removed.',
               left, 1361, lw, size=23)
    assert end < 1440
    end = para('¹ Passes per kernel plane. ² Full 8-bit reference. Host checks are timed separately.',
               right, 1398, rw, size=20)
    assert end < 1455, end
    c.save()
    return path


if __name__ == '__main__':
    print('Created', build_poster('--draft' in sys.argv))
