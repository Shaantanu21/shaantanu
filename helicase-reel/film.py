"""Helicase: a 10-second vertical reel.

A worker named Helicase stands at the replication fork and karate-chops the
hydrogen bonds between DNA base pairs, faster and faster until her hands blur,
so the double helix ends up unzipped into two single strands.

Everything is drawn here with Cairo + NumPy. Picture and sound share one clock:
the number of base pairs opened, p(t), drives the DNA, the hands and the audio.

    python3 film.py still 3.2 out.png [scale]
    python3 film.py frames [scale] | ffmpeg ...   (raw RGB to stdout)
    python3 film.py audio score.wav
"""
import math
import sys

import cairo
import numpy as np

W, H = 1080, 1920
FPS = 30
DUR = 10.0
CX, YF = 540.0, 860.0      # fork position
S = 66.0                   # px between base pairs
A = 150.0                  # helix half-width
BP_TURN = 10.0
P0 = 5.8                   # base pairs already opened on frame one

T_RAMP0, T_RAMP1, T_PEAK1, T_STOP = 1.6, 6.2, 7.6, 8.0
R_SLOW, R_FAST = 3.5, 46.0

# ---------------------------------------------------------------- clock


def rate(t):
    if t < T_RAMP0:
        return R_SLOW
    if t < T_RAMP1:
        u = (t - T_RAMP0) / (T_RAMP1 - T_RAMP0)
        return R_SLOW * math.exp(math.log(R_FAST / R_SLOW) * u)
    if t < T_PEAK1:
        return R_FAST
    if t < T_STOP:
        u = (t - T_PEAK1) / (T_STOP - T_PEAK1)
        return R_FAST * (1 - u) ** 2
    return 0.0


_DT = 1 / 4800
_TT = np.arange(0, DUR + 0.5, _DT)
_PP = P0 + np.concatenate([[0], np.cumsum([rate(x) * _DT for x in _TT[:-1]])])


def bp(t):
    return float(np.interp(t, _TT, _PP))


def snap_events():
    """(time, index) for each base pair crossing the fork."""
    ev = []
    first = math.floor(P0) + 1
    last = math.floor(_PP[-1])
    for i in range(first, last + 1):
        k = np.searchsorted(_PP, i)
        if k < len(_TT):
            ev.append((float(_TT[k]), i))
    return ev


EVENTS = snap_events()

# ---------------------------------------------------------------- sequence
_rng = np.random.default_rng(7)
SEQ = _rng.choice(list("ATGC"), size=1200)
PAIR = {"A": "T", "T": "A", "G": "C", "C": "G"}
COL = {
    "A": (1.0, 0.36, 0.40),
    "T": (0.30, 0.66, 1.0),
    "G": (0.25, 0.88, 0.55),
    "C": (1.0, 0.82, 0.26),
}


def base_of(i):
    return SEQ[i % len(SEQ)]


def nbonds(i):
    return 3 if base_of(i) in "GC" else 2


def bonds_broken(p):
    n = 0
    for i in range(1, int(math.floor(p)) + 1):
        n += nbonds(i)
    return n


BONDS_AT_START = bonds_broken(P0)

# ---------------------------------------------------------------- helpers


def lerp(a, b, u):
    return a + (b - a) * u


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def ease_in(u):
    return u ** 3


def ease_out(u):
    return 1 - (1 - u) ** 3


def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def text(ctx, s, x, y, size, rgb, face="Inter", weight=1, align="c", alpha=1.0):
    ctx.select_font_face(face, 0, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if align == "c":
        x = x - ext.x_advance / 2
    elif align == "r":
        x = x - ext.x_advance
    ctx.move_to(x, y)
    ctx.set_source_rgba(*rgb, alpha)
    ctx.show_text(s)
    return ext.x_advance


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


# ---------------------------------------------------------------- background
_bg_rng = np.random.default_rng(3)
MOTES = _bg_rng.random((90, 4))


def draw_bg(ctx, t, speed):
    g = cairo.RadialGradient(CX, YF, 80, CX, YF, 1500)
    g.add_color_stop_rgb(0, *hexc("#24305e"))
    g.add_color_stop_rgb(0.5, *hexc("#141a3a"))
    g.add_color_stop_rgb(1, *hexc("#090b1c"))
    ctx.set_source(g)
    ctx.paint()
    # drifting nucleoplasm motes; they stream past faster as she speeds up
    for mx, my, ms, mz in MOTES:
        y = (my * H + t * 30 * (0.4 + mz) + _PPmote(t) * (0.3 + mz)) % (H + 40) - 20
        x = mx * W + 12 * math.sin(t * 0.7 + ms * 9)
        r = 1.5 + 3.5 * mz
        ctx.set_source_rgba(0.6, 0.7, 1.0, 0.10 + 0.18 * mz)
        if speed > 12:
            ln = min(90, (speed - 12) * 2.2) * (0.3 + mz)
            ctx.set_line_width(r * 1.4)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(x, y - ln)
            ctx.line_to(x, y)
            ctx.stroke()
        else:
            ctx.arc(x, y, r, 0, 2 * math.pi)
            ctx.fill()


def _PPmote(t):
    return (bp(t) - P0) * S * 0.6


# ---------------------------------------------------------------- DNA geometry


def helix_x(i_cont, p):
    """x of strand 1 for continuous base index above the fork."""
    th = 2 * math.pi * i_cont / BP_TURN
    above = (i_cont - p) * S  # px above fork
    w = math.exp(-max(above, 0) / (1.4 * S))
    target = -math.pi / 2 + 2 * math.pi * round((th + math.pi / 2) / (2 * math.pi))
    th = lerp(th, target, w)
    return CX + A * math.sin(th), math.cos(th)


def split_xy(d, side):
    """Point on an opened strand, d px past the fork. side -1 = left."""
    a = A + 420 * (1 - math.exp(-d / 360))
    b = 0.86 * d + 0.0004 * d * d
    return CX + side * a, YF + b


def split_tangent(d, side):
    x0, y0 = split_xy(max(d - 2, 0), side)
    x1, y1 = split_xy(d + 2, side)
    l = math.hypot(x1 - x0, y1 - y0) or 1
    return (x1 - x0) / l, (y1 - y0) / l


def draw_backbone_seg(ctx, x0, y0, x1, y1, depth, strand):
    base = (0.62, 0.72, 1.0) if strand == 1 else (0.86, 0.62, 1.0)
    k = 0.45 + 0.55 * (depth + 1) / 2
    ctx.set_source_rgb(base[0] * k, base[1] * k, base[2] * k)
    ctx.set_line_width(16 + 6 * depth)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(x0, y0)
    ctx.line_to(x1, y1)
    ctx.stroke()


def draw_hbond_dashes(ctx, x, y, n, alpha=1.0, vertical=False):
    ctx.set_source_rgba(1, 1, 1, 0.95 * alpha)
    ctx.set_line_width(3.2)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    sp = 6.5
    for k in range(n):
        o = (k - (n - 1) / 2) * sp
        if vertical:
            ctx.move_to(x + o, y - 7)
            ctx.line_to(x + o, y + 7)
        else:
            ctx.move_to(x - 7, y + o)
            ctx.line_to(x + 7, y + o)
        ctx.stroke()


def draw_dna(ctx, p, t):
    # ---- opened strands (below fork), drawn first: they pass behind her
    max_d = 1500
    for side, strand in ((-1, 1), (1, 2)):
        ctx.set_line_width(18)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        c = (0.62, 0.72, 1.0) if strand == 1 else (0.86, 0.62, 1.0)
        ctx.set_source_rgb(*[v * 0.8 for v in c])
        ctx.move_to(*split_xy(0, side))
        d = 0
        while d < max_d:
            d += 12
            ctx.line_to(*split_xy(d, side))
        ctx.stroke()
    # dangling bases on opened strands
    i_lo = int(math.floor(p))
    for i in range(i_lo, i_lo - 40, -1):
        d = (p - i) * S
        if d < 0 or d > max_d:
            continue
        b1 = base_of(i)
        b2 = PAIR[b1]
        for side, b in ((-1, b1), (1, b2)):
            x, y = split_xy(d, side)
            tx, ty = split_tangent(d, side)
            nx, ny = -ty * side, tx * side   # normal pointing inward-ish
            if nx * -side < 0:
                nx, ny = -nx, -ny
            # base stub swings from horizontal (just snapped) to the normal
            u = smooth(d / (1.2 * S))
            hx, hy = -side * 1.0, 0.0
            bx, by = lerp(hx, nx, u), lerp(hy, ny, u)
            bl = math.hypot(bx, by) or 1
            bx, by = bx / bl, by / bl
            L = A - 26
            ctx.set_source_rgb(*COL[b])
            ctx.set_line_width(20)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(x, y)
            ctx.line_to(x + bx * L, y + by * L)
            ctx.stroke()
            # half H-bonds still fizzing right after the snap
            if d < S * 0.9:
                fade = 1 - d / (S * 0.9)
                draw_hbond_dashes(ctx, x + bx * (L + 14), y + by * (L + 14),
                                  nbonds(i), alpha=fade * 0.6)

    # ---- intact helix (above fork)
    i_hi = int(math.ceil(p))
    y_top = -80
    i_top = p + (YF - y_top) / S
    segs = []
    step = 0.08
    ic = p
    prev = None
    while ic <= i_top + step:
        y = YF - (ic - p) * S
        x1, dep = helix_x(ic, p)
        x2 = 2 * CX - x1
        if prev:
            px1, px2, py, pdep = prev
            segs.append((dep, px1, py, x1, y, 1))
            segs.append((-dep, px2, py, x2, y, 2))
        prev = (x1, x2, y, dep)
        ic += step
    for sg in segs:
        if sg[0] < 0:
            draw_backbone_seg(ctx, sg[1], sg[2], sg[3], sg[4], sg[0], sg[5])
    # rungs
    for i in range(i_hi, int(i_top) + 2):
        y = YF - (i - p) * S
        x1, dep = helix_x(i, p)
        x2 = 2 * CX - x1
        b1 = base_of(i)
        b2 = PAIR[b1]
        mid = (x1 + x2) / 2
        gap = 16 if abs(x2 - x1) > 60 else abs(x2 - x1) * 0.2
        sgn = 1 if x2 > x1 else -1
        k = 0.7 + 0.3 * (1 - abs(dep))
        ctx.set_line_width(20)
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        ctx.set_source_rgb(*[v * k for v in COL[b1]])
        ctx.move_to(x1, y)
        ctx.line_to(mid - sgn * gap, y)
        ctx.stroke()
        ctx.set_source_rgb(*[v * k for v in COL[b2]])
        ctx.move_to(mid + sgn * gap, y)
        ctx.line_to(x2, y)
        ctx.stroke()
        if abs(x2 - x1) > 60:
            draw_hbond_dashes(ctx, mid, y, nbonds(i), vertical=True)
    for sg in segs:
        if sg[0] >= 0:
            draw_backbone_seg(ctx, sg[1], sg[2], sg[3], sg[4], sg[0], sg[5])


# ---------------------------------------------------------------- character
SKIN = hexc("#b9794f")
SKIN_D = hexc("#8e5a39")
SUIT = hexc("#ff7a1a")
SUIT_D = hexc("#d65e0a")
HAT = hexc("#ffd23f")
SHOULDER_Y = 1205
SH_L = (CX - 92, SHOULDER_Y)
SH_R = (CX + 92, SHOULDER_Y)
L1, L2 = 192, 182
STRIKE = (CX, YF + 18)


def hand_path(u, side):
    """u in [0,1): 0 = impact. side -1 left hand (swings in from the left)."""
    U = (CX + side * 240, YF - 170)   # wind-up, high and outside
    F = (CX - side * 70, YF + 85)     # follow-through, stays above her head
    SX, SY = STRIKE[0] + side * 18, STRIKE[1]
    if u < 0.08:                        # contact: hand drives through the rung
        v = u / 0.08
        return SX - side * 22 * v, SY + 16 * v
    if u < 0.26:
        v = ease_out((u - 0.08) / 0.18)
        return lerp(SX - side * 22, F[0], v), lerp(SY + 16, F[1], v)
    if u < 0.72:
        v = smooth((u - 0.26) / 0.46)
        x = lerp(F[0], U[0], v)
        y = lerp(F[1], U[1], v) + math.sin(v * math.pi) * 30
        return x, y
    v = ease_in((u - 0.72) / 0.28)
    return lerp(U[0], SX, v), lerp(U[1], SY, v)


REST_L_BROW = (CX - 30, 1010)
REST_R_HIP = (CX + 150, 1440)


def hand_targets(t, p):
    ul = (p % 2.0) / 2.0
    ur = ((p - 1) % 2.0) / 2.0
    hl = hand_path(ul, -1)
    hr = hand_path(ur, 1)
    if t > T_STOP:
        v = smooth((t - T_STOP) / 0.45)
        wipe = math.sin((t - T_STOP - 0.45) * 9) * 55 if t > T_STOP + 0.45 else 0
        bl = (REST_L_BROW[0] + wipe * smooth((t - T_STOP - 0.45) / 0.2), REST_L_BROW[1])
        hl = (lerp(hl[0], bl[0], v), lerp(hl[1], bl[1], v))
        hr = (lerp(hr[0], REST_R_HIP[0], v), lerp(hr[1], REST_R_HIP[1], v))
    return hl, hr


def ik(sh, tgt, side):
    dx, dy = tgt[0] - sh[0], tgt[1] - sh[1]
    d = min(max(math.hypot(dx, dy), 30), L1 + L2 - 1)
    phi = math.atan2(dy, dx)
    a = math.acos(max(-1, min(1, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d))))
    cands = [phi + a, phi - a]
    # elbow outward from the body
    best = max(cands, key=lambda ang: side * math.cos(ang))
    ex, ey = sh[0] + L1 * math.cos(best), sh[1] + L1 * math.sin(best)
    hx = ex + L2 * math.cos(math.atan2(tgt[1] - ey, tgt[0] - ex))
    hy = ey + L2 * math.sin(math.atan2(tgt[1] - ey, tgt[0] - ex))
    return (ex, ey), (hx, hy)


def draw_arm(ctx, sh, tgt, side):
    el, hd = ik(sh, tgt, side)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_source_rgb(*SUIT_D)
    ctx.set_line_width(50)
    ctx.move_to(*sh)
    ctx.line_to(*el)
    ctx.line_to(*hd)
    ctx.stroke()
    ctx.set_source_rgb(*SUIT)
    ctx.set_line_width(40)
    ctx.move_to(*sh)
    ctx.line_to(*el)
    ctx.line_to(*hd)
    ctx.stroke()
    # knife-hand
    ang = math.atan2(hd[1] - el[1], hd[0] - el[0])
    ctx.save()
    ctx.translate(*hd)
    ctx.rotate(ang)
    ctx.set_source_rgb(*SKIN_D)
    rrect(ctx, -6, -19, 72, 38, 17)
    ctx.fill()
    ctx.set_source_rgb(*SKIN)
    rrect(ctx, -4, -16, 68, 32, 15)
    ctx.fill()
    # thumb tucked
    ctx.set_source_rgb(*SKIN_D)
    ctx.set_line_width(4)
    ctx.move_to(14, -8 * side)
    ctx.line_to(36, -8 * side)
    ctx.stroke()
    ctx.restore()
    # cuff
    ctx.set_source_rgb(1, 1, 1)
    ctx.set_line_width(8)
    cx_, cy_ = lerp(el[0], hd[0], 0.9), lerp(el[1], hd[1], 0.9)
    nx, ny = -math.sin(ang), math.cos(ang)
    ctx.move_to(cx_ + nx * 21, cy_ + ny * 21)
    ctx.line_to(cx_ - nx * 21, cy_ - ny * 21)
    ctx.stroke()
    return hd


def draw_body(ctx, t, speed, effort):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    # legs, wide stance; knees dip a little with each strike
    bob = 6 * math.sin(bp(t) * math.pi) * min(1, speed / 8) if t < T_STOP else 0
    hipy = 1500 + bob
    for side in (-1, 1):
        ctx.set_source_rgb(*SUIT_D)
        ctx.set_line_width(64)
        ctx.move_to(CX + side * 48, hipy)
        ctx.line_to(CX + side * 120, 1650)
        ctx.line_to(CX + side * 150, 1790)
        ctx.stroke()
        ctx.set_source_rgb(*hexc("#2a2f45"))
        rrect(ctx, CX + side * 150 - 48 + side * 14, 1775, 96, 46, 18)
        ctx.fill()
    # torso
    ctx.set_source_rgb(*SUIT)
    ctx.move_to(CX - 108, SHOULDER_Y - 18)
    ctx.curve_to(CX - 125, 1330, CX - 100, 1460, CX - 82, hipy + 20)
    ctx.line_to(CX + 82, hipy + 20)
    ctx.curve_to(CX + 100, 1460, CX + 125, 1330, CX + 108, SHOULDER_Y - 18)
    ctx.close_path()
    ctx.fill()
    # zip + belt + patch
    ctx.set_source_rgb(*SUIT_D)
    ctx.set_line_width(5)
    ctx.move_to(CX, SHOULDER_Y)
    ctx.line_to(CX, hipy)
    ctx.stroke()
    ctx.set_source_rgb(*hexc("#2a2f45"))
    ctx.rectangle(CX - 96, hipy - 34, 192, 30)
    ctx.fill()
    ctx.set_source_rgb(*HAT)
    rrect(ctx, CX - 16, hipy - 31, 32, 24, 5)
    ctx.fill()
    ctx.set_source_rgb(1, 1, 1)
    ctx.arc(CX - 55, SHOULDER_Y + 85, 30, 0, 2 * math.pi)
    ctx.fill()
    # tiny double-helix logo on the patch
    ctx.set_line_width(4)
    for ph, c in ((0, (0.62, 0.72, 1.0)), (math.pi, (0.86, 0.62, 1.0))):
        ctx.set_source_rgb(*[v * 0.7 for v in c])
        for k in range(21):
            yy = SHOULDER_Y + 85 - 20 + k * 2
            xx = CX - 55 + 11 * math.sin(k / 20 * 2 * math.pi * 1.2 + ph)
            if k == 0:
                ctx.move_to(xx, yy)
            else:
                ctx.line_to(xx, yy)
        ctx.stroke()
    # neck
    ctx.set_source_rgb(*SKIN_D)
    ctx.rectangle(CX - 26, SHOULDER_Y - 70, 52, 60)
    ctx.fill()


def draw_head(ctx, t, speed, effort):
    hx, hy = CX, 1070
    shake = 0
    if effort > 0.5 and t < T_STOP:
        shake = 3 * math.sin(t * 90)
    hx += shake
    # hair bun peeking out behind
    ctx.set_source_rgb(*hexc("#2b1b14"))
    ctx.arc(hx + 70, hy + 20, 34, 0, 2 * math.pi)
    ctx.fill()
    # face
    ctx.set_source_rgb(*SKIN)
    ctx.arc(hx, hy, 92, 0, 2 * math.pi)
    ctx.fill()
    ctx.set_source_rgb(*SKIN_D)
    ctx.arc(hx - 94, hy + 8, 16, 0, 2 * math.pi)
    ctx.arc(hx + 94, hy + 8, 16, 0, 2 * math.pi)
    ctx.fill()
    # hard hat
    ctx.set_source_rgb(*HAT)
    ctx.arc(hx, hy - 30, 96, math.pi, 2 * math.pi)
    ctx.fill()
    rrect(ctx, hx - 118, hy - 44, 236, 26, 12)
    ctx.fill()
    ctx.set_source_rgb(*hexc("#e0b21e"))
    ctx.rectangle(hx - 10, hy - 124, 20, 84)
    ctx.fill()
    text(ctx, "H", hx, hy - 58, 30, hexc("#7a5a00"), face="Inter Black")
    done = t > T_STOP + 0.1
    # eyes look up at the fork while working, at the viewer at the end
    look = (0, -7) if not done else (0, 2)
    for side in (-1, 1):
        ex, ey = hx + side * 34, hy + 8
        ctx.set_source_rgb(1, 1, 1)
        ctx.save()
        ctx.translate(ex, ey)
        ctx.scale(1, 1.15)
        ctx.arc(0, 0, 17, 0, 2 * math.pi)
        ctx.restore()
        ctx.fill()
        ctx.set_source_rgb(0.08, 0.06, 0.06)
        ctx.arc(ex + look[0], ey + look[1], 9, 0, 2 * math.pi)
        ctx.fill()
        # brows: furrow deepens with effort, lift at the end
        ctx.set_source_rgb(*hexc("#2b1b14"))
        ctx.set_line_width(8)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        tilt = 6 + 12 * effort if not done else -6
        ctx.move_to(ex - side * 18, ey - 30 - (0 if not done else 4))
        ctx.line_to(ex + side * 16, ey - 30 + side * 0 + tilt * 1)
        ctx.stroke()
    # mouth
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if done:
        ctx.set_source_rgb(*hexc("#5a2418"))
        ctx.arc(hx, hy + 44, 26, 0.15 * math.pi, 0.85 * math.pi)
        ctx.set_line_width(7)
        ctx.stroke()
    elif effort > 0.35:
        # gritted teeth
        w = 30 + 14 * effort
        ctx.set_source_rgb(*hexc("#5a2418"))
        rrect(ctx, hx - w, hy + 44, 2 * w, 22, 9)
        ctx.fill()
        ctx.set_source_rgb(1, 1, 1)
        rrect(ctx, hx - w + 4, hy + 48, 2 * w - 8, 14, 6)
        ctx.fill()
        ctx.set_source_rgb(*hexc("#c9b9a8"))
        ctx.set_line_width(2)
        for k in range(1, 5):
            xx = hx - w + 4 + k * (2 * w - 8) / 5
            ctx.move_to(xx, hy + 48)
            ctx.line_to(xx, hy + 62)
            ctx.stroke()
    else:
        ctx.set_source_rgb(*hexc("#5a2418"))
        ctx.set_line_width(7)
        ctx.move_to(hx - 22, hy + 52)
        ctx.line_to(hx + 22, hy + 50)
        ctx.stroke()
    # sweat
    if effort > 0.45 or (T_STOP < t < T_STOP + 1.0):
        for k in range(2):
            ph = (t * 1.6 + k * 0.5) % 1.0
            sx = hx + (110 if k == 0 else -112)
            sy = hy - 40 + ph * 90
            a = 1 - ph
            ctx.set_source_rgba(0.6, 0.85, 1.0, a)
            ctx.move_to(sx, sy - 16)
            ctx.curve_to(sx + 10, sy, sx + 10, sy + 10, sx, sy + 10)
            ctx.curve_to(sx - 10, sy + 10, sx - 10, sy, sx, sy - 16)
            ctx.fill()


# ---------------------------------------------------------------- sparks
def draw_sparks(ctx, t):
    for (te, i) in EVENTS:
        age = t - te
        if age < 0 or age > 0.38:
            continue
        rng = np.random.default_rng(1000 + i)
        n = nbonds(i) * 3
        u = age / 0.38
        # flash ring
        ctx.set_source_rgba(1, 1, 0.85, (1 - u) ** 2 * 0.8)
        ctx.set_line_width(5 * (1 - u) + 1)
        ctx.arc(STRIKE[0], STRIKE[1] - 18, 16 + 70 * ease_out(u), 0, 2 * math.pi)
        ctx.stroke()
        for k in range(n):
            ang = rng.uniform(-math.pi, math.pi)
            spd = rng.uniform(260, 620)
            x = STRIKE[0] + math.cos(ang) * spd * age
            y = STRIKE[1] - 18 + math.sin(ang) * spd * age + 500 * age * age
            rot = ang + age * rng.uniform(-20, 20)
            ctx.save()
            ctx.translate(x, y)
            ctx.rotate(rot)
            ctx.set_source_rgba(1, 1, 1, (1 - u))
            ctx.set_line_width(4)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.move_to(-8, 0)
            ctx.line_to(8, 0)
            ctx.stroke()
            ctx.restore()


# ---------------------------------------------------------------- overlay
def draw_overlay(ctx, t, p, speed):
    # top: title + legend
    end = smooth((t - (T_STOP + 0.3)) / 0.35)
    g = cairo.LinearGradient(0, 0, 0, 520)
    g.add_color_stop_rgba(0, 0.035, 0.045, 0.11, 0.92)
    g.add_color_stop_rgba(0.72, 0.035, 0.045, 0.11, 0.80)
    g.add_color_stop_rgba(1, 0.035, 0.045, 0.11, 0.0)
    ctx.set_source(g)
    ctx.rectangle(0, 0, W, 520)
    ctx.fill()
    text(ctx, "HELICASE", CX, 190, 128, (1, 1, 1), face="Inter Black")
    text(ctx, "breaks the hydrogen bonds", CX, 262, 46, hexc("#c9d2ff"), weight=1)
    text(ctx, "that hold DNA together", CX, 318, 46, hexc("#c9d2ff"), weight=1)
    # legend chips
    lx = CX - 330
    ly = 392
    for (b1, b2, n, x0) in (("A", "T", 2, lx), ("G", "C", 3, lx + 360)):
        ctx.set_source_rgba(1, 1, 1, 0.08)
        rrect(ctx, x0, ly - 40, 300, 60, 30)
        ctx.fill()
        ctx.set_source_rgb(*COL[b1])
        ctx.arc(x0 + 36, ly - 10, 15, 0, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgb(*COL[b2])
        ctx.arc(x0 + 104, ly - 10, 15, 0, 2 * math.pi)
        ctx.fill()
        text(ctx, b1, x0 + 36, ly, 22, (0.1, 0.1, 0.15), face="Inter Black")
        text(ctx, b2, x0 + 104, ly, 22, (0.1, 0.1, 0.15), face="Inter Black")
        draw_hbond_dashes(ctx, x0 + 70, ly - 10, n, vertical=True)
        text(ctx, f"{n} H-bonds", x0 + 136, ly + 2, 32, (1, 1, 1), weight=1, align="l")

    # bottom: counter
    broken = bonds_broken(p) - BONDS_AT_START + 0
    panel_a = 1 - smooth((t - (T_STOP + 0.1)) / 0.2)
    if panel_a > 0.01:
        ctx.set_source_rgba(0, 0, 0, 0.45 * panel_a)
        rrect(ctx, CX - 330, 1600, 660, 190, 36)
        ctx.fill()
        text(ctx, "H-BONDS BROKEN", CX, 1660, 38, hexc("#9fb0ff"), weight=1, alpha=panel_a)
        pop = 0
        for (te, i) in EVENTS:
            if 0 <= t - te < 0.12:
                pop = max(pop, 1 - (t - te) / 0.12)
        text(ctx, f"{broken:,}", CX, 1760, 96 + 14 * pop, (1, 1, 1), face="Inter Black",
             alpha=panel_a)
    # speed callouts
    if 3.3 < t < T_STOP:
        word, t0 = ("FASTER", 3.3) if t < 5.4 else ("FASTER!!", 5.4)
        a = smooth((t - t0) / 0.15) * (1 - smooth((t - (T_STOP - 0.2)) / 0.2))
        ctx.save()
        ctx.translate(CX + 300, 640)
        ctx.rotate(-0.18)
        sc = 1 + 0.06 * math.sin(t * 30)
        ctx.scale(sc, sc)
        text(ctx, word, 0, 0, 64, HAT, face="Inter Black", alpha=a)
        ctx.restore()

    # end card
    if end > 0:
        y0 = 1540 + 40 * (1 - end)
        ctx.set_source_rgba(1, 1, 1, 0.96 * end)
        rrect(ctx, 70, y0, W - 140, 300, 40)
        ctx.fill()
        text(ctx, "DNA unzipped: two strands,", CX, y0 + 76, 46, hexc("#141a3a"),
             weight=1, alpha=end)
        text(ctx, "ready to be copied.", CX, y0 + 132, 46, hexc("#141a3a"),
             weight=1, alpha=end)
        text(ctx, "Real helicase: up to ~1,000", CX, y0 + 208, 42, hexc("#d65e0a"),
             face="Inter Black", alpha=end)
        text(ctx, "base pairs every second", CX, y0 + 260, 42, hexc("#d65e0a"),
             face="Inter Black", alpha=end)


# ---------------------------------------------------------------- frame


def effort_of(t):
    return min(1.0, max(0.0, (rate(t) - 6) / 30))


def draw_scene(ctx, t):
    p = bp(t)
    speed = rate(t)
    effort = effort_of(t)
    ctx.save()
    # camera shake grows with speed; one jolt on the final hit
    sh = max(0, speed - 14) / 32 * 9
    jolt = 14 * math.exp(-(t - T_STOP) * 14) if t > T_STOP else 0
    ox = sh * math.sin(t * 77.0) + jolt * math.sin(t * 60)
    oy = sh * math.cos(t * 63.0) + jolt * math.cos(t * 55)
    # slow push-in during the frenzy, settle back at the end
    zoom = 1 + 0.06 * smooth((t - 2) / 5) - 0.06 * smooth((t - T_STOP) / 0.8)
    ctx.translate(CX + ox, YF + 200 + oy)
    ctx.scale(zoom, zoom)
    ctx.translate(-CX, -(YF + 200))
    draw_bg(ctx, t, speed)
    draw_dna(ctx, p, t)
    draw_body(ctx, t, speed, effort)
    draw_head(ctx, t, speed, effort)
    hl, hr = hand_targets(t, p)
    draw_arm(ctx, SH_L, hl, -1)
    draw_arm(ctx, SH_R, hr, 1)
    draw_sparks(ctx, t)
    # speed lines converging on the fork
    if speed > 18 and t < T_STOP:
        a = min(1, (speed - 18) / 20) * 0.35
        rng = np.random.default_rng(int(t * 240))
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for k in range(26):
            ang = rng.uniform(0, 2 * math.pi)
            r0 = rng.uniform(360, 520)
            r1 = r0 + rng.uniform(200, 600)
            ctx.set_source_rgba(1, 1, 1, a)
            ctx.set_line_width(rng.uniform(2, 6))
            ctx.move_to(STRIKE[0] + math.cos(ang) * r0, STRIKE[1] + math.sin(ang) * r0)
            ctx.line_to(STRIKE[0] + math.cos(ang) * r1, STRIKE[1] + math.sin(ang) * r1)
            ctx.stroke()
    ctx.restore()


def render(t, scale=1.0):
    w, h = int(W * scale), int(H * scale)
    speed = rate(t)
    n = 1 if speed < 7 else min(12, int(math.ceil(speed / 4.5)))
    acc = None
    for k in range(n):
        ts = t + (k / n) / FPS if n > 1 else t
        surf = cairo.ImageSurface(cairo.FORMAT_RGB24, w, h)
        ctx = cairo.Context(surf)
        ctx.scale(scale, scale)
        draw_scene(ctx, ts)
        surf.flush()
        a = np.ndarray((h, w, 4), np.uint8, surf.get_data()).astype(np.float32)
        acc = a if acc is None else acc + a
    acc /= n
    # titles and counter are sharp: drawn once over the blurred scene
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    ctx.scale(scale, scale)
    draw_overlay(ctx, t, bp(t), speed)
    surf.flush()
    o = np.ndarray((h, w, 4), np.uint8, surf.get_data()).astype(np.float32)
    al = o[:, :, 3:4] / 255.0
    acc = acc * (1 - al) + o  # premultiplied over
    # BGRA -> RGB
    return np.ascontiguousarray(acc[:, :, [2, 1, 0]].round().astype(np.uint8))


# ---------------------------------------------------------------- sound
SR = 48000


def synth_audio(path):
    import wave
    n = int(DUR * SR)
    L = np.zeros(n)
    R = np.zeros(n)
    rng = np.random.default_rng(11)
    tt = np.arange(n) / SR

    def add(sig, t0, pan, gain):
        i0 = int(t0 * SR)
        if i0 >= n:
            return
        sig = sig[: n - i0]
        gl = math.cos((pan + 1) * math.pi / 4) * gain
        gr = math.sin((pan + 1) * math.pi / 4) * gain
        L[i0:i0 + len(sig)] += sig * gl
        R[i0:i0 + len(sig)] += sig * gr

    # --- one snap per base pair: hand thwack + bond crackle
    for (te, i) in EVENTS:
        if te > DUR:
            continue
        r = rate(te)
        left = i % 2 == 0
        pan = -0.45 if left else 0.45
        m = int(0.09 * SR)
        x = np.arange(m) / SR
        thump = np.sin(2 * math.pi * (150 - 500 * x) * x) * np.exp(-x / 0.025)
        noise = rng.standard_normal(m)
        hp = np.diff(noise, prepend=0)
        crack = hp * np.exp(-x / 0.006)
        f = 2300 if nbonds(i) == 3 else 1800
        tick = np.sin(2 * math.pi * f * x) * np.exp(-x / 0.012)
        # each broken H-bond: a tiny extra pop
        pops = np.zeros(m)
        for b in range(nbonds(i)):
            o = int((0.004 + 0.006 * b) * SR)
            pl = min(m - o, int(0.01 * SR))
            pops[o:o + pl] += np.sin(2 * math.pi * (3200 + 500 * b) * x[:pl]) * np.exp(-x[:pl] / 0.003)
        sig = 0.55 * thump + 0.35 * crack + 0.28 * tick + 0.25 * pops
        g = 0.9 / (1 + r / 14)
        add(sig, te, pan, g)

    # --- rising whoosh + drone tracking her speed
    rates = np.array([rate(x) for x in tt[::48]])
    rates = np.interp(tt, tt[::48], rates)
    lvl = np.clip((rates - 4) / 42, 0, 1)
    wn = rng.standard_normal(n)
    # crude band-pass with moving centre: two one-pole filters
    out = np.zeros(n)
    lp = 0.0
    lp2 = 0.0
    for k in range(n):
        fc = 300 + 3500 * lvl[k]
        a = math.exp(-2 * math.pi * fc / SR)
        lp = (1 - a) * wn[k] + a * lp
        lp2 = (1 - 0.995) * lp + 0.995 * lp2
        out[k] = lp - lp2
    whoosh = out * lvl ** 1.5 * 0.9
    L += whoosh * (1 + 0.3 * np.sin(2 * math.pi * 3 * tt))
    R += whoosh * (1 - 0.3 * np.sin(2 * math.pi * 3 * tt))

    f0 = 55 * (1 + lvl)
    ph = 2 * math.pi * np.cumsum(f0) / SR
    drone = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph))
    env = np.clip(tt / 0.4, 0, 1) * np.where(tt < T_STOP, 1.0,
                                              np.exp(-(tt - T_STOP) / 0.05))
    drone *= env * (0.12 + 0.22 * lvl)
    L += drone
    R += drone

    # --- the stop: big hit + bright chime, then a relieved "phew"
    m = int(2.0 * SR)
    x = np.arange(m) / SR
    boom = np.sin(2 * math.pi * (90 - 30 * x) * x) * np.exp(-x / 0.18)
    chime = sum(np.sin(2 * math.pi * f * x) * np.exp(-x / d) * a
                for f, d, a in ((880, 0.9, 0.5), (1320, 0.7, 0.35),
                                (1760, 0.5, 0.25), (2640, 0.3, 0.12)))
    add(boom * 0.9, T_STOP, 0, 1)
    add(chime * 0.5, T_STOP, -0.2, 1)
    add(chime * 0.5, T_STOP + 0.012, 0.2, 1)
    m2 = int(0.7 * SR)
    x2 = np.arange(m2) / SR
    nz = rng.standard_normal(m2)
    lpv = 0.0
    phew = np.zeros(m2)
    for k in range(m2):
        fc = 1400 - 1000 * (k / m2)
        a = math.exp(-2 * math.pi * fc / SR)
        lpv = (1 - a) * nz[k] + a * lpv
        phew[k] = lpv
    phew *= np.sin(np.pi * x2 / x2[-1]) ** 2 * 0.9
    add(phew, T_STOP + 0.55, 0, 1)

    # gentle pad under the end card
    pad = np.zeros(n)
    for f in (220, 277.18, 329.63):
        pad += np.sin(2 * math.pi * f * tt) * 0.05
    pad *= np.clip((tt - T_STOP - 0.2) / 0.6, 0, 1) * np.clip((DUR - tt) / 0.6, 0, 1)
    L += pad
    R += pad

    # fades at the edges and normalise to -3 dBFS sample peak
    fade = np.clip(tt / 0.01, 0, 1) * np.clip((DUR - tt) / 0.25, 0, 1)
    L *= fade
    R *= fade
    peak = max(np.abs(L).max(), np.abs(R).max())
    # gentle soft-clip to bring loudness up for a phone speaker
    drive = 2.2
    L = np.tanh(L / peak * drive)
    R = np.tanh(R / peak * drive)
    peak = max(np.abs(L).max(), np.abs(R).max())
    g = 10 ** (-5 / 20) / peak
    st = np.stack([L * g, R * g], 1)
    pcm = (np.clip(st, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- cli
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "still":
        from PIL import Image
        t = float(sys.argv[2])
        sc = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
        Image.fromarray(render(t, sc)).save(sys.argv[3])
    elif cmd == "frames":
        sc = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
        start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        end = int(sys.argv[4]) if len(sys.argv) > 4 else int(DUR * FPS)
        out = sys.stdout.buffer
        for f in range(start, end):
            out.write(render(f / FPS, sc).tobytes())
    elif cmd == "audio":
        synth_audio(sys.argv[2])
