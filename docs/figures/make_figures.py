#!/usr/bin/env python3
"""Regenerate the SVG figures in docs/figures/ (run: python3 docs/figures/make_figures.py).

Every number is read from the committed records under code/results/ or copied from the
named paper file; nothing is estimated. Uses the vendored, dependency-free svgchart.py.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import svgchart as S
from svgchart import E, _fmt

GREEN, BLUE, AMBER, RED, GREY = '#16a34a', '#2563eb', '#d97706', '#dc2626', '#64748b'
SRC_PAL = ['#0891b2', '#7c3aed', '#db2777', '#65a30d', '#ea580c', '#475569', '#2563eb', '#ca8a04']
EXTRA = ('<style>.pt{font-size:13px;font-weight:700}.tag{font-size:10px;fill:#6b7280}'
         '.big{font-size:28px;font-weight:800}.kl{font-size:12px}'
         '@media (prefers-color-scheme: dark){.tag{fill:#9ca3af}}</style>')


def jload(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return json.load(f)


def n_lines(*parts):
    with open(os.path.join(ROOT, *parts), encoding='utf-8') as f:
        return sum(1 for line in f if line.strip())


def dashboard(title, subtitle, kpis, donut, panels, source, w=760):
    out = [EXTRA]; y = 44
    out.append(f'<text class="s" x="14" y="{y}">{E(subtitle)}</text>'); y += 14
    per = 4 if len(kpis) % 3 else 3; per = min(per, len(kpis)); gap = 10
    cw = (w - 28 - (per - 1) * gap) / per
    for i, (val, lab, tag) in enumerate(kpis):
        r, c = divmod(i, per); x = 14 + c * (cw + gap); yy = y + r * 86
        col = [GREEN, BLUE, AMBER, RED, GREY, '#0891b2', '#7c3aed', '#db2777'][i % 8] if not isinstance(val, tuple) else val[1]
        v = val[0] if isinstance(val, tuple) else val
        out.append(f'<rect class="card" x="{x:.1f}" y="{yy}" width="{cw:.1f}" height="76" rx="10"/>'
                   f'<rect x="{x:.1f}" y="{yy}" width="4" height="76" rx="2" fill="{col}"/>'
                   f'<text class="big" x="{x+14:.1f}" y="{yy+36}" style="fill:{col}">{E(str(v))}</text>'
                   f'<text class="kl" x="{x+14:.1f}" y="{yy+55}">{E(lab)}</text>'
                   f'<text class="tag" x="{x+14:.1f}" y="{yy+69}">{E(tag)}</text>')
    y += ((len(kpis) + per - 1) // per) * 86 + 6
    half = (w - 38) / 2

    def panel_box(x, yy, pw, ph, ptitle):
        out.append(f'<rect class="card" x="{x:.1f}" y="{yy:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="10"/>'
                   f'<text class="pt" x="{x+12:.1f}" y="{yy+22:.1f}">{E(ptitle)}</text>')

    def draw_donut(x, yy, pw, d):
        dt, items, center = d
        ph = max(200, 70 + 24 * len(items)); panel_box(x, yy, pw, ph, dt)
        tot = sum(n for _, n, _ in items) or 1; cx, cy, r, rw = x + 80, yy + 30 + (ph - 30) / 2, 56, 24; a = -math.pi / 2
        for lab, n, col in items:
            f = n / tot
            if not n: continue
            if f >= 0.9999:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="none" stroke="{col}" stroke-width="{rw}"><title>{E(lab)}: {n}</title></circle>'); continue
            b = a + 2 * math.pi * f; large = 1 if f > 0.5 else 0
            x1, y1, x2, y2 = cx + r * math.cos(a), cy + r * math.sin(a), cx + r * math.cos(b), cy + r * math.sin(b)
            out.append(f'<path d="M{x1:.1f},{y1:.1f} A{r},{r} 0 {large} 1 {x2:.1f},{y2:.1f}" fill="none" stroke="{col}" stroke-width="{rw}"><title>{E(lab)}: {n} ({f:.0%})</title></path>')
            a = b
        out.append(f'<text class="big" x="{cx:.1f}" y="{cy+6:.1f}" text-anchor="middle">{E(center)}</text>')
        ly = cy - 12 * len(items) + 14
        for i, (lab, n, col) in enumerate(items):
            yy2 = ly + i * 24
            out.append(f'<rect x="{x+150:.1f}" y="{yy2-11:.1f}" width="12" height="12" rx="3" fill="{col}"/>'
                       f'<text class="v" x="{x+168:.1f}" y="{yy2:.1f}">{n} · {n/tot:.0%}</text>'
                       f'<text class="l" x="{x+232:.1f}" y="{yy2:.1f}">{E(lab)}</text>')
        return ph

    def draw_hbars(x, yy, pw, p, fmt=None):
        _, pt, items = p; row = 26; ph = 40 + row * len(items) + 8; panel_box(x, yy, pw, ph, pt)
        items = [(it[0], it[1], it[2] if len(it) > 2 else '') for it in items]
        labw = min(pw * 0.5, max(60, 6.2 * max(len(l) for l, _, _ in items) + 12)); mx = max(n for _, n, _ in items) or 1; bw = pw - labw - 74
        for i, (lab, n, unit) in enumerate(items):
            ry = yy + 36 + i * row; bl = bw * n / mx; col = SRC_PAL[i % len(SRC_PAL)]
            txt = fmt(n) if fmt else _fmt(n)
            out.append(f'<text class="l" x="{x+labw:.1f}" y="{ry+14:.1f}" text-anchor="end">{E(lab)}</text>'
                       f'<rect x="{x+labw+8:.1f}" y="{ry+2:.1f}" width="{max(bl,2):.1f}" height="16" rx="4" fill="{col}"><title>{E(lab)}: {txt}{E(unit)}</title></rect>'
                       f'<text class="v" x="{x+labw+14+bl:.1f}" y="{ry+15:.1f}">{txt}{E(unit)}</text>')
        return ph

    rest = list(panels)
    # row 1: donut left + first panel right
    hd = draw_donut(14, y, half, donut)
    if rest:
        p = rest.pop(0); hp = draw_hbars(24 + half, y, half, p); y += max(hd, hp) + 10
    else:
        y += hd + 10
    while rest:
        p = rest.pop(0); y += draw_hbars(14, y, w - 28, p) + 10
    h = y + 22
    desc = title + '. ' + '; '.join(f'{lab} {v[0] if isinstance(v, tuple) else v}' for v, lab, _ in kpis) + '. ' + donut[0] + ': ' + ', '.join(f'{lab} {n}' for lab, n, _ in donut[1])
    return S._wrap(w, h, title, ''.join(out), source, desc)


def two_panel(title, subtitle, ltitle, litems, lunit, rtitle, ritems, runit, source, w=760):
    row = 30; top = 82; ph = top + row * max(len(litems), len(ritems)) + 30
    out = [EXTRA]
    out.append(f'<text class="t" x="12" y="26">{E(title)}</text>')
    out.append(f'<text class="s" x="12" y="44">{E(subtitle)}</text>')
    half = (w - 36) / 2
    for pi, (x, ttl, items, unit) in enumerate([(12, ltitle, litems, lunit), (24 + half, rtitle, ritems, runit)]):
        out.append(f'<rect class="card" x="{x:.1f}" y="56" width="{half:.1f}" height="{ph-46:.1f}" rx="10"/>')
        out.append(f'<text class="pt" x="{x+10:.1f}" y="76">{E(ttl)}</text>')
        mx = max(v for _, v in items) or 1; labw = 132; bw = half - labw - 66
        for i, (lab, v) in enumerate(items):
            ry = 86 + i * row; bl = bw * v / mx; col = SRC_PAL[i % len(SRC_PAL)]
            out.append(f'<text class="l" x="{x+labw-4:.1f}" y="{ry+14:.1f}" text-anchor="end">{E(lab)}</text>'
                       f'<rect x="{x+labw+4:.1f}" y="{ry+2:.1f}" width="{max(bl,2):.1f}" height="16" rx="4" fill="{col}"><title>{E(lab)}: {v}{E(unit)}</title></rect>'
                       f'<text class="v" x="{x+labw+10+bl:.1f}" y="{ry+15:.1f}">{v:g}{E(unit)}</text>')
    return S._wrap(w, int(ph + 14), title, ''.join(out), source, subtitle)


# ---------------------------------------------------------------- data (read from committed files)
T4_ROUNDS = [
    ('S1 + S2', ['code', 'results', 'gpu_energy', 'records_session1.jsonl'], ['code', 'results', 'gpu_energy', 'records_session2.jsonl']),
    ('R3', ['code', 'results', 'gpu_energy_r3', 'records_r3_t4.jsonl']),
    ('R4', ['code', 'results', 'gpu_energy_r4', 'records_r4_t4.jsonl']),
    ('R5', ['code', 'results', 'gpu_energy_r5', 'records_r5_t4.jsonl']),
    ('R6b corrected', ['code', 'results', 'gpu_energy_r6', 'records_r6b_t4.jsonl']),
    ('R7', ['code', 'results', 'gpu_energy_r7', 'records_r7_z2b.jsonl'], ['code', 'results', 'gpu_energy_r7', 'records_r7_z3d.jsonl']),
]
ROUND_COLORS = [BLUE, '#0891b2', GREEN, AMBER, '#7c3aed', '#db2777']

if __name__ == '__main__':
    t4_counts = [(name, sum(n_lines(*p) for p in parts)) for name, *parts in T4_ROUNDS]
    t4_total = sum(n for _, n in t4_counts)
    archived = n_lines('code', 'results', 'gpu_energy_r6', 'records_r6_t4.jsonl')
    cpu = jload('code', 'results', 'cpu_probe', 'cpu_hierarchy_summary.json')
    cpu_pts = cpu['points']
    cpu_records = n_lines('code', 'results', 'cpu_probe', 'cpu_hierarchy_records.jsonl')
    disk_records = n_lines('code', 'results', 'disk_tier', 'records.jsonl') + n_lines('code', 'results', 'disk_tier', 'records_run2.jsonl')
    accel_records = n_lines('code', 'results', 'colab_probe', 'records.jsonl')
    ge = jload('code', 'results', 'gpu_energy', 'summary.json')

    # Fig. 1: dashboard
    sel = {0.5, 4, 16, 48, 96, 128, 256}
    cpu_bars = [(f"{p['w_mib']:g} MiB (R_C={p['r_c']:g})", round(p['lat_ns_mean'], 1), ' ns') for p in cpu_pts if p['w_mib'] in sel]
    ratio_bars = [
        ('T4 OPT-350M', 1.2), ('T4 1.3B prefill', 1.4), ('T4 1.3B decode', 8.3), ('T4 (A100 summary row: 1.35)', 1.35),
    ]
    ratio_bars = [
        ('T4 (Table 2 row 1)', 2.83), ('T4 Kaggle S1', 12.5), ('T4 Kaggle S2', 13.2), ('T4 Kaggle R3', 9.9),
        ('T4 OPT-350M', 1.2), ('T4 1.3B prefill', 1.4), ('T4 1.3B decode', 8.3), ('NVIDIA A100', 1.35), ('Google TPU v5e', 1.23),
    ]
    svg = dashboard(
        'ORION — evidence and format dashboard',
        'Nature Electronics submission · measured evidence from committed records · analytical rows kept separate',
        [
            ('3,487', 'body words', '≤ 3,500 · README submission state'),
            (('150', BLUE), 'abstract words', '≤ 150 · unreferenced'),
            (('6', GREEN), 'display items', '≤ 6 · Fig.1–3 + Table 1–3'),
            (('50', '#7c3aed'), 'references', 'guideline ≤ 50'),
            (f'{t4_total:,}', 'T4 window records', '6 rounds · committed JSONL'),
            (f'{len(cpu_pts)}', 'CPU working sets', f'× 7 trials = {cpu_records} records'),
        ],
        ('T4 per-window records by round (committed)', [(name, n, ROUND_COLORS[i]) for i, (name, n) in enumerate(t4_counts)], f'{t4_total:,}'),
        [
            ('hbars', 'CPU pointer-chain latency (ns)', cpu_bars),
            ('hbars', 'Step-time ratio cap-limited / resident', [(l, v, '×') for l, v in ratio_bars]),
        ],
        'code/results/* (computed at generation) · README.md submission state · paper/generated_* macros')
    S.save(os.path.join(HERE, 'orion-dashboard.svg'), svg)
    print('wrote orion-dashboard.svg')

    # Fig. 2: evidence inventory
    inv = [
        (f'disk-tier decoding (2 sessions)', disk_records, ' records'),
        (f'T4 S1 + S2 windows', t4_counts[0][1], ' records'),
        (f'T4 R3', t4_counts[1][1], ' records'),
        (f'T4 R4', t4_counts[2][1], ' records'),
        (f'T4 R5', t4_counts[3][1], ' records'),
        (f'T4 R6b corrected', t4_counts[4][1], ' records'),
        (f'T4 R7 (z2b + z3d)', t4_counts[5][1], ' records'),
        (f'CPU pointer-chain probe', cpu_records, ' records'),
        (f'accelerators (T4, A100, TPU)', accel_records, ' records'),
        (f'archived R6 (excluded)', archived, ' records'),
    ]
    S.save(os.path.join(HERE, 'evidence-inventory.svg'), S.hbars(
        'ORION evidence inventory — committed records by source',
        [a for a, _, _ in inv], [b for _, b, _ in inv], unit='', source='line counts of code/results/**/*.jsonl; archived R6 excluded from analysis (see paper/submission/ERRATA.md)'))
    print('wrote evidence-inventory.svg')

    # Fig. 3: T4 anchor (energy + bandwidth) read from summary.json
    p1 = next(x for x in ge['p1_stream'] if x['size_mib'] == 512)
    page_gross = next(x for x in ge['p2_h2d'] if x['size_mib'] == 512 and not x['host_pinned'])['energy_gross_pj_per_bit']['mean']
    page_bw = next(x for x in ge['p2_h2d'] if x['size_mib'] == 512 and not x['host_pinned'])['bandwidth_gbs']['mean']
    r4 = jload('code', 'results', 'gpu_energy_r4', 'summary.json')
    rows4 = r4['interconnect']['rows']
    peer = next(r for r in rows4 if r.get('kind') == 'd2d_peer' and r.get('size_mib') == 512)
    pin4 = next(r for r in rows4 if r.get('kind') == 'h2d_pinned' and r.get('size_mib') == 512)
    checks = ge['checks']
    e_items = [
        ('L2 inc. (4 MiB)', round(checks['H1_l2_vs_device_streaming']['energy_inc_l2_pj_bit'], 1)),
        ('T4 stream inc.', round(p1['energy_incremental_pj_per_bit']['mean'], 1)),
        ('T4 stream gross', round(p1['energy_gross_pj_per_bit']['mean'], 1)),
        ('H2D pinned gross', round(pin4['energy_gross_pj_per_bit']['mean'], 1)),
        ('H2D pageable gross', round(page_gross, 1)),
        ('PCIe peer gross', round(peer['energy_gross_pj_per_bit']['mean'], 1)),
    ]
    b_items = [
        ('L2 (4 MiB)', round(checks['H1_l2_vs_device_streaming']['bandwidth_l2_gbs'], 1)),
        ('T4 stream (512 MiB)', round(p1['bandwidth_gbs']['mean'], 1)),
        ('H2D pinned 512', round(pin4['bandwidth_gbs']['mean'], 1)),
        ('H2D pageable 512', round(page_bw, 1)),
        ('PCIe peer 512', round(peer['bandwidth_gbs']['mean'], 1)),
    ]
    S.save(os.path.join(HERE, 't4-anchor.svg'), two_panel(
        'Measured Tesla T4 board anchor (NVML + pinned-memory probes)',
        'Board-level NVML telemetry on one T4; not chip-only or HBM-interface. 512 MiB rows, mean over committed windows.',
        'Energy per bit (pJ/bit)', e_items, ' pJ/bit', 'Bandwidth (GB/s)', b_items, ' GB/s',
        'code/results/gpu_energy/summary.json + gpu_energy_r4/summary.json · 512 MiB rows (computed at generation)'))
    print('wrote t4-anchor.svg')

    # Fig. 4: two-ratio framework diagram
    W, H = 760, 470
    o = [EXTRA,
         '<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#64748b"/></marker></defs>',
         '<text class="t" x="12" y="26">ORION in one picture — two dimensionless ratios and three screening labels</text>',
         '<text class="s" x="12" y="44">R_C = fast-memory capacity / working set · R_B = compute time / compulsory transfer · θ_C = 0.50, θ_B = 1</text>']
    o.append('<rect class="card" x="12" y="56" width="364" height="86" rx="10"/>'
             '<text class="pt" x="24" y="80">Residency ratio R_C = C_fast / W</text>'
             '<text class="l" x="24" y="102">share of the active data that fits in fast memory</text>'
             '<text class="l" x="24" y="120">floor: f_nonresident ≥ max(0, 1 − R_C)</text>')
    o.append('<rect class="card" x="384" y="56" width="364" height="86" rx="10"/>'
             '<text class="pt" x="396" y="80">Overlap ratio R_B = B_slow·T_comp / D</text>'
             '<text class="l" x="396" y="102">compute time relative to the transfer it must hide</text>'
             '<text class="l" x="396" y="120">floor: f_exposed ≥ max(0, 1 − R_B)</text>')
    o.append('<line x1="194" y1="142" x2="194" y2="160" stroke="#64748b" stroke-width="1.6" marker-end="url(#ar)"/>'
             '<line x1="566" y1="142" x2="566" y2="160" stroke="#64748b" stroke-width="1.6" marker-end="url(#ar)"/>')
    o.append('<rect class="card" x="12" y="162" width="736" height="46" rx="10"/>'
             '<text class="pt" x="24" y="190">θ_C = 0.50 (majority residency; sensitivity swept 0.40–0.60) · θ_B = 1 (sign of the ideal-overlap remainder)</text>')
    labels = [
        (12, 'Capacity-limited', 'R_C < 0.50', ['grow usable capacity or compress', 'the working set'], AMBER),
        (260, 'I/O-limited', 'R_C ≥ 0.50 and R_B < 1', ['overlap alone cannot fix it;', 'raise bandwidth B* = D / T_comp'], BLUE),
        (508, 'Coordination-dominated', 'R_C ≥ 0.50 and R_B ≥ 1', ['transfer already hides behind', 'compute; check sync overhead'], GREEN),
    ]
    for x, lab, cond, lines, col in labels:
        o.append(f'<rect class="card" x="{x}" y="224" width="240" height="118" rx="10"/>'
                 f'<rect x="{x}" y="224" width="240" height="4" rx="2" fill="{col}"/>'
                 f'<text class="pt" x="{x+12}" y="250">{E(lab)}</text>'
                 f'<text class="v" x="{x+12}" y="272">{E(cond)}</text>')
        for j, ln in enumerate(lines):
            o.append(f'<text class="l" x="{x+12}" y="{276+20+j*17}">{E(ln)}</text>')
    o.append('<rect class="card" x="12" y="360" width="736" height="66" rx="10"/>'
             '<text class="pt" x="24" y="384">Reporting contract (paper Table 3)</text>'
             '<text class="s" x="24" y="404">Each number, table and figure is regenerated from committed JSON/JSONL by one command; simulated path = software tests only.</text>'
             '<text class="s" x="24" y="420">Failures and unsuccessful probes are retained in the inventory; corrections are recorded in paper/submission/ERRATA.md.</text>')
    S.save(os.path.join(HERE, 'ratio-framework.svg'), S._wrap(W, H, 'ORION two-ratio framework', ''.join(o),
           'paper/section/025_topical_sections.tex §regime · threshold sensitivity θ_C 0.40–0.60',
           'Two ratios R_C and R_B map an operating point to capacity-limited, I/O-limited or coordination-dominated labels.'))
    print('wrote ratio-framework.svg')
