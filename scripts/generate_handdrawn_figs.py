#!/usr/bin/env python3
"""Generate authentic Excalidraw / hand-drawn academic paper TikZ figures.

Implements a deterministic Rough.js-inspired double-stroke Cubic Bezier &
45-degree pen-hachure vector generator that outputs standalone XeLaTeX/TikZ
files for:
  1. report/fig_method_overview.tex  (Main Hero Speculative Decoding Diagram)
  2. report/fig_kv_architecture.tex  (GPU Timeline + KV Tape + Causal Mask)
"""

from __future__ import annotations

import math
import random
from pathlib import Path


class RoughTikzCanvas:
    """Rough.js-style hand-sketched double-stroke & hachure generator for TikZ."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.lines: list[str] = []

    def emit(self, s: str) -> None:
        self.lines.append(s)

    def _j(self, amp: float) -> float:
        return self.rng.uniform(-amp, amp)

    def _bezier_seg(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        rough: float = 0.022,
    ) -> str:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return f"({x1:.3f},{y1:.3f}) -- ({x2:.3f},{y2:.3f})"
        amp = min(rough, dist * 0.045)
        nx, ny = -dy / dist, dx / dist
        jx1 = x1 + self._j(amp * 0.45)
        jy1 = y1 + self._j(amp * 0.45)
        jx2 = x2 + self._j(amp * 0.45)
        jy2 = y2 + self._j(amp * 0.45)
        c1x = x1 + dx * 0.33 + nx * self._j(amp)
        c1y = y1 + dy * 0.33 + ny * self._j(amp)
        c2x = x1 + dx * 0.67 + nx * self._j(amp)
        c2y = y1 + dy * 0.67 + ny * self._j(amp)
        return (
            f"({jx1:.3f},{jy1:.3f}) .. controls ({c1x:.3f},{c1y:.3f}) "
            f"and ({c2x:.3f},{c2y:.3f}) .. ({jx2:.3f},{jy2:.3f})"
        )

    def sketchy_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "inkDark",
        lw: float = 0.85,
        rough: float = 0.022,
        dashed: bool = False,
        double: bool = True,
        opacity: float = 1.0,
    ) -> None:
        dash_opt = ", dash pattern=on 3.2pt off 2.2pt" if dashed else ""
        op_opt = f", opacity={opacity:.2f}" if opacity < 0.99 else ""
        p1 = self._bezier_seg(x1, y1, x2, y2, rough=rough)
        self.emit(f"\\draw[draw={color}, line width={lw:.2f}pt, line cap=round{dash_opt}{op_opt}] {p1};")
        if double and not dashed:
            p2 = self._bezier_seg(x1, y1, x2, y2, rough=rough * 0.75)
            self.emit(
                f"\\draw[draw={color}, line width={lw * 0.55:.2f}pt, line cap=round, "
                f"opacity={0.55 * opacity:.2f}] {p2};"
            )

    def sketchy_polygon(
        self,
        pts: list[tuple[float, float]],
        stroke: str = "inkDark",
        fill: str | None = None,
        fill_opacity: float = 0.85,
        hachure_color: str | None = None,
        hachure_spacing: float = 0.14,
        hachure_opacity: float = 0.42,
        hachure_angle_deg: float = 42.0,
        lw: float = 0.85,
        rough: float = 0.020,
        dashed: bool = False,
        double: bool = True,
    ) -> None:
        coords = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts) + " -- cycle"
        if fill:
            # Slightly jittered soft wash polygon
            fpts = [(x + self._j(rough * 0.4), y + self._j(rough * 0.4)) for x, y in pts]
            fcoords = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in fpts) + " -- cycle"
            self.emit(f"\\fill[fill={fill}, fill opacity={fill_opacity:.2f}] {fcoords};")

        if hachure_color:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            diag = math.hypot(xmax - xmin, ymax - ymin)
            cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            ang = math.radians(hachure_angle_deg)
            dx, dy = math.cos(ang), math.sin(ang)
            nx, ny = -dy, dx
            self.emit("\\begin{scope}")
            self.emit(f"  \\clip {coords};")
            steps = int(diag / hachure_spacing) + 2
            for k in range(-steps, steps + 1):
                off = k * hachure_spacing + self._j(hachure_spacing * 0.12)
                px, py = cx + nx * off, cy + ny * off
                x1, y1 = px - dx * diag, py - dy * diag
                x2, y2 = px + dx * diag, py + dy * diag
                seg = self._bezier_seg(x1, y1, x2, y2, rough=0.016)
                self.emit(
                    f"  \\draw[draw={hachure_color}, line width=0.50pt, line cap=round, "
                    f"opacity={hachure_opacity:.2f}] {seg};"
                )
            self.emit("\\end{scope}")

        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            self.sketchy_line(
                x1, y1, x2, y2, color=stroke, lw=lw, rough=rough, dashed=dashed, double=double
            )

    def sketchy_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        stroke: str = "inkDark",
        fill: str | None = "white",
        fill_opacity: float = 0.92,
        hachure_color: str | None = None,
        hachure_spacing: float = 0.14,
        hachure_opacity: float = 0.38,
        lw: float = 0.85,
        rough: float = 0.018,
        dashed: bool = False,
        double: bool = True,
        chamfer: float = 0.05,
    ) -> None:
        c = min(chamfer, w * 0.18, h * 0.18)
        if c > 0.005:
            pts = [
                (x + c, y),
                (x + w - c, y),
                (x + w, y + c),
                (x + w, y + h - c),
                (x + w - c, y + h),
                (x + c, y + h),
                (x, y + h - c),
                (x, y + c),
            ]
        else:
            pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        self.sketchy_polygon(
            pts,
            stroke=stroke,
            fill=fill,
            fill_opacity=fill_opacity,
            hachure_color=hachure_color,
            hachure_spacing=hachure_spacing,
            hachure_opacity=hachure_opacity,
            lw=lw,
            rough=rough,
            dashed=dashed,
            double=double,
        )

    def highlighter_swipe(
        self,
        x: float,
        y: float,
        w: float,
        h: float = 0.22,
        color: str = "hlYellow",
        opacity: float = 0.55,
    ) -> None:
        pts = [
            (x, y + self._j(0.015)),
            (x + w, y + 0.01 + self._j(0.015)),
            (x + w - 0.03, y + h + self._j(0.015)),
            (x + 0.02, y + h - 0.01 + self._j(0.015)),
        ]
        coords = " -- ".join(f"({px:.3f},{py:.3f})" for px, py in pts) + " -- cycle"
        self.emit(f"\\fill[fill={color}, fill opacity={opacity:.2f}, rounded corners=1.5pt] {coords};")

    def sketchy_arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        bend: float = 0.0,
        color: str = "inkDark",
        lw: float = 0.90,
        head_len: float = 0.17,
        head_angle_deg: float = 27.0,
        dashed: bool = False,
        both_ends: bool = False,
    ) -> None:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        nx, ny = -dy / dist, dx / dist
        mx, my = 0.5 * (x1 + x2) + nx * bend, 0.5 * (y1 + y2) + ny * bend
        c1x = x1 + (mx - x1) * 0.68 + self._j(0.015)
        c1y = y1 + (my - y1) * 0.68 + self._j(0.015)
        c2x = x2 + (mx - x2) * 0.68 + self._j(0.015)
        c2y = y2 + (my - y2) * 0.68 + self._j(0.015)

        dash_opt = ", dash pattern=on 3.2pt off 2.2pt" if dashed else ""
        self.emit(
            f"\\draw[draw={color}, line width={lw:.2f}pt, line cap=round{dash_opt}] "
            f"({x1:.3f},{y1:.3f}) .. controls ({c1x:.3f},{c1y:.3f}) and ({c2x:.3f},{c2y:.3f}) .. ({x2:.3f},{y2:.3f});"
        )
        if not dashed:
            self.emit(
                f"\\draw[draw={color}, line width={lw * 0.52:.2f}pt, line cap=round, opacity=0.52] "
                f"({x1 + self._j(0.01):.3f},{y1 + self._j(0.01):.3f}) .. controls "
                f"({c1x + self._j(0.018):.3f},{c1y + self._j(0.018):.3f}) and "
                f"({c2x + self._j(0.018):.3f},{c2y + self._j(0.018):.3f}) .. "
                f"({x2 + self._j(0.01):.3f},{y2 + self._j(0.01):.3f});"
            )

        # Open hand-sketched V arrowhead tangent to (c2 -> p2)
        tx, ty = x2 - c2x, y2 - c2y
        tlen = math.hypot(tx, ty) or 1.0
        ux, uy = tx / tlen, ty / tlen
        ang = math.radians(head_angle_deg)
        for sgn in (1.0, -1.0):
            ca, sa = math.cos(sgn * ang), math.sin(sgn * ang)
            wx = x2 - head_len * (ux * ca - uy * sa) + self._j(0.010)
            wy = y2 - head_len * (ux * sa + uy * ca) + self._j(0.010)
            self.sketchy_line(x2, y2, wx, wy, color=color, lw=lw, rough=0.010, double=True)

        if both_ends:
            tx0, ty0 = x1 - c1x, y1 - c1y
            tlen0 = math.hypot(tx0, ty0) or 1.0
            ux0, uy0 = tx0 / tlen0, ty0 / tlen0
            for sgn in (1.0, -1.0):
                ca, sa = math.cos(sgn * ang), math.sin(sgn * ang)
                wx = x1 - head_len * (ux0 * ca - uy0 * sa) + self._j(0.010)
                wy = y1 - head_len * (ux0 * sa + uy0 * ca) + self._j(0.010)
                self.sketchy_line(x1, y1, wx, wy, color=color, lw=lw, rough=0.010, double=True)

    def hand_check(self, cx: float, cy: float, scale: float = 0.16, color: str = "greenStroke") -> None:
        x1, y1 = cx - 0.85 * scale, cy - 0.05 * scale
        x2, y2 = cx - 0.20 * scale, cy - 0.72 * scale
        x3, y3 = cx + 1.05 * scale, cy + 0.82 * scale
        self.sketchy_line(x1, y1, x2, y2, color=color, lw=1.35, rough=0.010)
        self.sketchy_line(x2, y2, x3, y3, color=color, lw=1.35, rough=0.012)

    def hand_cross(self, cx: float, cy: float, scale: float = 0.14, color: str = "redStroke") -> None:
        self.sketchy_line(cx - scale, cy - scale, cx + scale, cy + scale, color=color, lw=1.30, rough=0.010)
        self.sketchy_line(cx - scale, cy + scale, cx + scale, cy - scale, color=color, lw=1.30, rough=0.010)

    def hand_brace_down(
        self, x1: float, x2: float, y: float, depth: float = 0.13, color: str = "inkMuted"
    ) -> None:
        xm = 0.5 * (x1 + x2)
        self.emit(
            f"\\draw[draw={color}, line width=0.72pt, line cap=round] "
            f"({x1:.3f},{y:.3f}) .. controls ({x1 + 0.06:.3f},{y - depth * 0.8:.3f}) and "
            f"({xm - 0.10:.3f},{y - depth * 0.4:.3f}) .. ({xm:.3f},{y - depth:.3f}) "
            f".. controls ({xm + 0.10:.3f},{y - depth * 0.4:.3f}) and "
            f"({x2 - 0.06:.3f},{y - depth * 0.8:.3f}) .. ({x2:.3f},{y:.3f});"
        )


PREAMBLE = r"""\documentclass[border=4pt]{standalone}
\usepackage[UTF8,scheme=plain]{ctex}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{newtxmath}
\usepackage{fontspec}
\setmainfont{texgyretermes}[
  Extension = .otf,
  UprightFont = *-regular,
  BoldFont = *-bold,
  ItalicFont = *-italic,
  BoldItalicFont = *-bolditalic,
]
\newfontfamily\hand{Chalkboard SE}
\newfontfamily\note{Noteworthy}
\setmonofont{Inconsolatazi4}[
  Extension = .otf,
  UprightFont = *-Regular,
  BoldFont = *-Bold,
  Scale = 0.90,
]
\usepackage{tikz}

% Excalidraw / hand-drawn academic paper color palette
\definecolor{inkDark}{HTML}{1E1E1E}
\definecolor{inkMuted}{HTML}{495057}
\definecolor{blueStroke}{HTML}{1971C2}
\definecolor{blueWash}{HTML}{E7F5FF}
\definecolor{blueHach}{HTML}{74C0FC}
\definecolor{greenStroke}{HTML}{2F9E44}
\definecolor{greenWash}{HTML}{EBFBEE}
\definecolor{greenHach}{HTML}{69DB7C}
\definecolor{amberStroke}{HTML}{E67700}
\definecolor{amberWash}{HTML}{FFF9DB}
\definecolor{amberHach}{HTML}{FFD43B}
\definecolor{redStroke}{HTML}{E03131}
\definecolor{redWash}{HTML}{FFF5F5}
\definecolor{redHach}{HTML}{FF8787}
\definecolor{purpleStroke}{HTML}{6741D9}
\definecolor{purpleWash}{HTML}{F3F0FF}
\definecolor{purpleHach}{HTML}{B197FC}
\definecolor{grayWash}{HTML}{F1F3F5}
\definecolor{grayHach}{HTML}{ADB5BD}
\definecolor{hlYellow}{HTML}{FFE066}
\definecolor{hlBlue}{HTML}{A5D8FF}
\definecolor{hlRed}{HTML}{FFC9C9}
\definecolor{hlGreen}{HTML}{B2F2BB}
"""


def build_fig_method_overview() -> str:
    c = RoughTikzCanvas(seed=2026)

    # ==================== ZONE A: PREFIX & DUAL DRAFTERS (x: 0.0 .. 5.75) ====================
    c.highlighter_swipe(0.10, 6.10, 4.55, h=0.26, color="hlYellow", opacity=0.45)
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\small, text=inkDark] at (0.12, 6.24) "
        r"{(a) Prefix \& Plug-and-Play Drafters};"
    )

    # Top prefix token chips: [def] [crop] [(] [self]   +   [,] anchor
    prefix_toks = [
        (0.14, 0.88, "def"),
        (1.09, 0.92, "crop"),
        (2.08, 0.64, "("),
        (2.79, 0.92, "self"),
    ]
    for tx, tw, tok in prefix_toks:
        c.sketchy_box(
            tx, 5.18, tw, 0.52,
            stroke="blueStroke", fill="blueWash", hachure_color="blueHach",
            hachure_spacing=0.16, hachure_opacity=0.25, lw=0.80,
        )
        c.emit(f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=inkDark] at ({tx + tw/2:.3f}, 5.44) {{{tok}}};")

    c.hand_brace_down(0.16, 3.69, 5.11, depth=0.13, color="blueStroke")
    c.emit(
        r"\node[font=\hand\tiny, text=blueStroke] at (1.92, 4.78) "
        r"{Cached prefix $x_{1:L-1}$ (frozen in KV)};"
    )

    # Unfed anchor x_L: [,]
    c.sketchy_box(
        4.02, 5.18, 0.86, 0.52,
        stroke="greenStroke", fill="greenWash", hachure_color="greenHach",
        hachure_spacing=0.14, hachure_opacity=0.30, lw=0.95,
    )
    c.emit(r"\node[font=\ttfamily\bfseries\scriptsize, text=inkDark] at (4.45, 5.44) {,};")
    c.emit(r"\node[font=\hand\tiny, text=greenStroke, align=center] at (4.45, 4.83) {Anchor $x_L$\\[0.5pt](unfed)};")

    # ---- Path 1: Small Draft LM (y: 2.50 .. 4.45) ----
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\scriptsize, text=greenStroke] at (0.14, 4.38) "
        r"{Path 1: Small Draft LM $q_\theta$ (0.5B–1.7B)};"
    )
    draft_steps = [
        (0.46, "pos"),
        (1.72, ":"),
        (2.98, "int"),
        (4.24, "="),
    ]
    # Short clean x_L input stub entering q_1 from the left (zero crossing!)
    c.emit(r"\node[font=\hand\tiny, text=greenStroke] at (0.04, 3.73) {$x_L$};")
    c.sketchy_arrow(0.22, 3.73, 0.52, 3.73, color="greenStroke", lw=0.78, head_len=0.11)

    for idx, (sx, dtok) in enumerate(draft_steps):
        # Mini neural network trapezoid
        trap = [
            (sx, 3.46),
            (sx + 0.96, 3.46),
            (sx + 0.78, 3.98),
            (sx + 0.18, 3.98),
        ]
        c.sketchy_polygon(
            trap, stroke="greenStroke", fill="greenWash",
            hachure_color="greenHach", hachure_spacing=0.13, hachure_opacity=0.36, lw=0.80,
        )
        c.emit(f"\\node[font=\\hand\\tiny, text=inkDark] at ({sx + 0.48:.3f}, 3.72) {{$q_{idx+1}$}};")
        # Emitted candidate token chip below
        c.sketchy_box(
            sx + 0.08, 2.78, 0.80, 0.42,
            stroke="amberStroke", fill="amberWash", lw=0.78,
        )
        c.emit(
            f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=inkDark] at ({sx + 0.48:.3f}, 2.99) {{{dtok}}};"
        )
        c.sketchy_arrow(sx + 0.48, 3.44, sx + 0.48, 3.23, color="inkDark", lw=0.72, head_len=0.11)
        if idx < 3:
            nx_x = draft_steps[idx + 1][0]
            # Autoregressive rollout arrow from token k to trapezoid k+1
            c.sketchy_arrow(
                sx + 0.90, 2.99, nx_x + 0.04, 3.64, bend=-0.12,
                color="amberStroke", lw=0.75, head_len=0.12,
            )

    c.emit(
        r"\node[font=\hand\tiny, text=inkMuted] at (2.78, 2.50) "
        r"{$K$ async $(1,1)$ CUDA Graphs $\rightarrow$ tokens $\hat{x}_{L+1:L+K}$ \& $q_1\dots q_K$};"
    )

    # Hand-drawn divider with "OR" badge (well separated from both Path 1 and Path 2)
    c.sketchy_line(0.25, 2.20, 5.35, 2.20, color="grayHach", lw=0.65, dashed=True)
    c.sketchy_box(2.48, 2.04, 0.64, 0.32, stroke="inkMuted", fill="white", lw=0.70)
    c.emit(r"\node[font=\hand\bfseries\tiny, text=inkMuted] at (2.80, 2.20) {OR};")

    # ---- Path 2: Prompt Lookup 0B (y: 0.14 .. 1.82) ----
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\scriptsize, text=amberStroke] at (0.14, 1.76) "
        r"{Path 2: $N$-gram Prompt Lookup ($0\text{B},\; c \approx 0$)};"
    )
    tape_cells = [
        (0.18, 0.56, "...", "grayWash", "inkMuted"),
        (0.78, 0.76, "self", "amberWash", "amberStroke"),
        (1.58, 0.54, ",", "amberWash", "amberStroke"),
        (2.26, 0.70, "pos", "greenWash", "greenStroke"),
        (3.00, 0.52, ":", "greenWash", "greenStroke"),
        (3.56, 0.68, "int", "greenWash", "greenStroke"),
        (4.28, 0.56, ")", "greenWash", "greenStroke"),
    ]
    for cx, cw, ctok, cfill, cstr in tape_cells:
        c.sketchy_box(cx, 0.76, cw, 0.40, stroke=cstr, fill=cfill, lw=0.75)
        c.emit(f"\\node[font=\\ttfamily\\bfseries\\tiny, text=inkDark] at ({cx + cw/2:.3f}, 0.96) {{{ctok}}};")

    # Symmetric bottom braces & upward-arching copy arrow above the cells (zero overlap!)
    c.hand_brace_down(0.78, 2.12, 0.72, depth=0.11, color="amberStroke")
    c.emit(r"\node[font=\hand\tiny, text=amberStroke] at (1.45, 0.45) {match suffix};")
    c.hand_brace_down(2.26, 4.84, 0.72, depth=0.11, color="greenStroke")
    c.emit(r"\node[font=\hand\tiny, text=greenStroke] at (3.55, 0.45) {copy next $K$!};")
    c.sketchy_arrow(1.45, 1.21, 3.55, 1.21, bend=0.25, color="greenStroke", lw=0.85, head_len=0.13)
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=inkMuted] at (0.16, 0.14) "
        r"{Dirac point-mass $q_i(v)=\mathbb{I}[v=d_i]$ (lossless at $T\ge 0$)};"
    )

    # Flowing arrows from Zone A into Zone B parallel input row
    c.sketchy_arrow(5.12, 2.99, 6.24, 1.24, bend=0.22, color="inkDark", lw=0.90, head_len=0.15)
    c.sketchy_arrow(4.92, 0.96, 6.24, 1.04, bend=-0.08, color="amberStroke", lw=0.85, head_len=0.14, dashed=True)

    # ==================== ZONE B: 1 PARALLEL TARGET PASS (x: 6.15 .. 12.10) ====================
    c.highlighter_swipe(6.22, 6.10, 5.45, h=0.26, color="hlBlue", opacity=0.45)
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\small, text=inkDark] at (6.24, 6.24) "
        r"{(b) 1 Parallel Target Pass};"
    )

    col_xs = [6.76, 7.92, 9.08, 10.24, 11.40]
    in_toks = [
        (",", "$x_L$", "greenStroke", "greenWash"),
        ("pos", "$\\hat{x}_{L+1}$", "amberStroke", "amberWash"),
        (":", "$\\hat{x}_{L+2}$", "amberStroke", "amberWash"),
        ("int", "$\\hat{x}_{L+3}$", "amberStroke", "amberWash"),
        ("=", "$\\hat{x}_{L+4}$", "amberStroke", "amberWash"),
    ]
    for cx, (tok, sub, st, fl) in zip(col_xs, in_toks):
        c.sketchy_box(cx - 0.44, 0.92, 0.88, 0.48, stroke=st, fill=fl, lw=0.82)
        c.emit(f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=inkDark] at ({cx:.3f}, 1.16) {{{tok}}};")
        c.emit(f"\\node[font=\\tiny, text=inkMuted] at ({cx:.3f}, 0.72) {{{sub}}};")
        # Vertical flow arrow into Target Trapezoid
        c.sketchy_arrow(cx, 1.43, cx, 1.88, color="inkDark", lw=0.75, head_len=0.11)

    c.emit(
        r"\node[font=\hand\tiny, text=blueStroke] at (9.08, 0.36) "
        r"{Fed simultaneously as 1 batch $[1,\, K+1]$ (same HBM weight read as 1 token!)};"
    )

    # Giant Target LLM Trapezoid (Leviathan et al. / EAGLE iconic visual)
    target_trap = [
        (6.20, 1.92),
        (11.96, 1.92),
        (11.66, 3.82),
        (6.50, 3.82),
    ]
    c.sketchy_polygon(
        target_trap,
        stroke="blueStroke",
        fill="blueWash",
        fill_opacity=0.92,
        hachure_color="blueHach",
        hachure_spacing=0.15,
        hachure_opacity=0.40,
        lw=1.05,
    )
    # Subtle internal horizontal layer stripes inside trapezoid
    for ly, inset in [(2.40, 0.08), (2.88, 0.16), (3.36, 0.23)]:
        c.sketchy_line(
            6.20 + inset, ly, 11.96 - inset, ly,
            color="blueStroke", lw=0.50, dashed=True, double=False, opacity=0.35,
        )
    # Clean cream/white hand-sketched label plaque in center of Target LLM trapezoid
    c.sketchy_box(6.88, 2.34, 4.40, 1.06, stroke="blueStroke", fill="white", fill_opacity=0.96, lw=0.82)
    c.emit(
        r"\node[align=center, font=\hand\bfseries\scriptsize, text=blueStroke] at (9.08, 3.08) "
        r"{Target LLM $p$ (Qwen3-8B / 2.5-7B)};"
    )
    c.emit(
        r"\node[align=center, font=\hand\tiny, text=inkDark] at (9.08, 2.66) "
        r"{Single $(1, K+1)$ CUDA Graph\\[0.5pt]conditioned on cached KV $x_{1:L-1}$};"
    )

    # Parallel output distributions p_1 .. p_5 emerging from top of Target Trapezoid
    out_specs = [
        ("pos", "$p_1$", "acc"),
        (":", "$p_2$", "acc"),
        ("int", "$p_3$", "acc"),
        ("=", "$p_4$", "rej"),
        ("->", "$p_5$", "bonus"),
    ]
    for cx, (otok, plbl, mode) in zip(col_xs, out_specs):
        c.sketchy_arrow(cx, 3.85, cx, 4.34, color="blueStroke", lw=0.78, head_len=0.11)
        c.emit(f"\\node[font=\\scriptsize\\bfseries, text=blueStroke] at ({cx + 0.24:.3f}, 4.08) {{{plbl}}};")
        if mode == "acc":
            c.sketchy_box(
                cx - 0.43, 4.38, 0.86, 0.50,
                stroke="greenStroke", fill="greenWash", hachure_color="greenHach",
                hachure_spacing=0.15, hachure_opacity=0.28, lw=0.88,
            )
            c.emit(f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=inkDark] at ({cx:.3f}, 4.63) {{{otok}}};")
            c.hand_check(cx, 5.20, scale=0.15, color="greenStroke")
        elif mode == "rej":
            c.sketchy_box(
                cx - 0.43, 4.38, 0.86, 0.50,
                stroke="redStroke", fill="redWash", hachure_color="redHach",
                hachure_spacing=0.13, hachure_opacity=0.38, lw=0.90,
            )
            c.emit(f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=redStroke] at ({cx:.3f}, 4.63) {{{otok}}};")
            # Strikeout line over rejected '='
            c.sketchy_line(cx - 0.30, 4.48, cx + 0.30, 4.78, color="redStroke", lw=1.05, rough=0.010)
            c.hand_cross(cx, 5.20, scale=0.14, color="redStroke")
            c.emit(r"\node[font=\hand\tiny, text=redStroke] at (10.24, 5.58) {Reject $i^*\!=4$};")
        else:
            c.sketchy_box(
                cx - 0.43, 4.38, 0.86, 0.50,
                stroke="purpleStroke", fill="purpleWash", lw=0.82, dashed=True,
            )
            c.emit(f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=purpleStroke] at ({cx:.3f}, 4.63) {{{otok}}};")
            c.emit(
                r"\node[font=\hand\tiny, text=purpleStroke, align=center] at (11.45, 5.18) "
                r"{Free Bonus!\\[0.5pt](if all $K$ $\checkmark$)};"
            )

    # Curved hand-drawn arrow from Rejected step i*=4 arching cleanly OVER Bonus badge into Zone C
    c.sketchy_arrow(10.88, 5.62, 12.68, 5.52, bend=0.36, color="redStroke", lw=0.98, head_len=0.16)

    # ==================== ZONE C: RESIDUAL HISTOGRAM & COMMIT (x: 12.45 .. 18.10) ====================
    c.highlighter_swipe(12.50, 6.10, 5.35, h=0.26, color="hlRed", opacity=0.45)
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\small, text=inkDark] at (12.52, 6.24) "
        r"{(c) Lossless Residual \& Commit};"
    )

    # ---- Probability Bar Histogram (p vs q & max(0, p-q)) at y: 3.38 .. 5.55 ----
    ax_x0, ax_y0 = 12.82, 3.56
    ax_w, ax_h = 4.95, 1.92
    # Axes
    c.sketchy_arrow(ax_x0, ax_y0, ax_x0, ax_y0 + ax_h, color="inkDark", lw=0.82, head_len=0.12)
    c.sketchy_arrow(ax_x0, ax_y0, ax_x0 + ax_w, ax_y0, color="inkDark", lw=0.82, head_len=0.12)
    c.emit(r"\node[rotate=90, font=\hand\tiny, text=inkMuted] at (12.56, 4.52) {Prob.};")

    # 4 vocab tokens at step i*=4: ")", "=", "None", "str"
    # Showing q(v) (orange dashed outline), overlap min(p,q) (blue wash), and excess max(0, p-q) (coral-red hachure!)
    hist_bars = [
        (")", 0.24, 1.56),      # q low, p high -> tall red residual!
        ("=", 1.32, 0.30),      # q high, p low -> rejected draft!
        ("None", 0.22, 0.48),   # small positive residual
        ("str", 0.34, 0.14),    # zero residual
    ]
    bw = 0.62
    for idx, (vtok, qh, ph) in enumerate(hist_bars):
        bx = ax_x0 + 0.34 + idx * 1.15
        ov = min(qh, ph)
        # Base overlap min(p, q) in soft blue wash
        c.sketchy_box(
            bx, ax_y0, bw, ov,
            stroke="blueStroke", fill="blueWash", lw=0.75, chamfer=0.0,
        )
        # Excess residual max(0, p - q) in bright coral-red 45-deg pen hachure!
        if ph > qh + 0.01:
            c.sketchy_box(
                bx, ax_y0 + qh, bw, ph - qh,
                stroke="redStroke", fill="redWash",
                hachure_color="redStroke", hachure_spacing=0.10, hachure_opacity=0.62,
                lw=0.92, chamfer=0.0,
            )
        # Draft q(v) dashed amber outline box for direct visual comparison
        c.sketchy_box(
            bx - 0.03, ax_y0, bw + 0.06, qh,
            stroke="amberStroke", fill=None, lw=0.82, dashed=True, double=False, chamfer=0.0,
        )
        c.emit(f"\\node[font=\\ttfamily\\bfseries\\tiny, text=inkDark] at ({bx + bw/2:.3f}, {ax_y0 - 0.20:.3f}) {{{vtok}}};")

    # Legend & callout inside histogram empty upper-right space
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=redStroke] at (14.12, 5.30) "
        r"{Residual $\max(0, p-q)$};"
    )
    c.sketchy_arrow(14.10, 5.26, 13.82, 4.78, bend=0.10, color="redStroke", lw=0.78, head_len=0.12)
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=amberStroke] at (15.10, 4.82) "
        r"{--- Draft $q(v)$};"
    )
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=blueStroke] at (15.10, 4.50) "
        r"{$\blacksquare$ $\min(p,q)$};"
    )

    # Mathematical exactness equation under histogram
    c.emit(
        r"\node[font=\scriptsize, text=inkDark] at (15.32, 2.86) "
        r"{$\alpha_i = \min\!\bigl(1,\tfrac{p_i}{q_i}\bigr),\quad "
        r"p'_{i^*}(v) \propto \max\bigl(0,\, p_{i^*}(v)-q_{i^*}(v)\bigr)$};"
    )
    c.emit(
        r"\node[font=\hand\tiny, text=greenStroke] at (15.32, 2.46) "
        r"{Exact marginal: $\mathbb{P}(Y=v)=\min(q,p)+\max(0,p-q)=p(v)$};"
    )

    # ---- Bottom-Right: Committed Stream & O(1) KV Rewind (y: 0.50 .. 2.15) ----
    c.sketchy_box(
        12.56, 0.62, 5.42, 1.56,
        stroke="inkDark", fill="grayWash", fill_opacity=0.55, lw=0.85,
    )
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\scriptsize, text=inkDark] at (12.70, 1.94) "
        r"{Committed Round Output (Live SSE):};"
    )
    out_stream = [
        (12.76, 0.74, "pos", "greenStroke", "greenWash"),
        (13.58, 0.56, ":", "greenStroke", "greenWash"),
        (14.22, 0.74, "int", "greenStroke", "greenWash"),
        (15.06, 0.68, ")", "redStroke", "redWash"),
    ]
    for ox, ow, otok, ost, ofl in out_stream:
        c.sketchy_box(ox, 1.24, ow, 0.44, stroke=ost, fill=ofl, lw=0.82)
        c.emit(f"\\node[font=\\ttfamily\\bfseries\\scriptsize, text=inkDark] at ({ox + ow/2:.3f}, 1.46) {{{otok}}};")

    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=redStroke] at (15.82, 1.46) "
        r"{$\leftarrow$ from $p'_{4}$!};"
    )
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=inkDark] at (12.70, 0.88) "
        r"{$O(1)$ Rewind: \texttt{cache\_len $\leftarrow L_{\text{new}}-1$} (resampled \texttt{)} is next $x_L$)};"
    )

    # Clean outer-margin hand-drawn feedback loop below y=0 (zero crossings over any elements!)
    c.emit(
        r"\draw[draw=greenStroke, line width=0.85pt, dash pattern=on 4pt off 2.4pt, line cap=round] "
        r"(15.25, 0.60) -- (15.25, -0.14) .. controls (15.25, -0.32) and (14.80, -0.32) .. (14.20, -0.32) "
        r"-- (0.35, -0.32) .. controls (-0.18, -0.32) and (-0.22, 0.08) .. (-0.22, 2.60) "
        r"-- (-0.22, 5.15) .. controls (-0.22, 5.44) and (-0.08, 5.44) .. (0.11, 5.44);"
    )
    c.sketchy_line(0.11, 5.44, -0.03, 5.52, color="greenStroke", lw=0.85, rough=0.006)
    c.sketchy_line(0.11, 5.44, -0.03, 5.36, color="greenStroke", lw=0.85, rough=0.006)
    c.emit(
        r"\node[fill=white, inner xsep=4pt, inner ysep=1pt, font=\hand\tiny, text=greenStroke] at (7.80, -0.32) "
        r"{Next round loop: append committed tokens $[1..n+1]$ \& rewind KV cursor in $O(1)$};"
    )

    body = "\n".join(c.lines)
    return PREAMBLE + "\n\\begin{document}\n\\begin{tikzpicture}\n" + body + "\n\\end{tikzpicture}\n\\end{document}\n"


def build_fig_kv_architecture() -> str:
    c = RoughTikzCanvas(seed=1337)

    # ==================== TOP HALF (a): GPU KERNEL TIMELINE (y: 4.15 .. 6.65) ====================
    c.highlighter_swipe(0.10, 6.26, 7.65, h=0.25, color="hlRed", opacity=0.45)
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\scriptsize, text=inkDark] at (0.12, 6.39) "
        r"{(a) 1-Round GPU Execution Timeline on L20X (4\,TB/s HBM3e)};"
    )

    # Row 1: Naive Eager DynamicCache Gantt Bar
    c.emit(
        r"\node[anchor=east, align=right, font=\hand\bfseries\tiny, text=redStroke] at (1.76, 5.72) "
        r"{Naive Eager\\[-1.5pt]\texttt{DynamicCache}};"
    )
    # Fragmented Python dispatch gaps + red torch.cat slices + tiny GPU compute slivers
    gx = 1.88
    for step_idx in range(4):
        # Gray Python dispatch overhead block
        c.sketchy_box(gx, 5.48, 0.56, 0.46, stroke="inkMuted", fill="grayWash", lw=0.68, chamfer=0.02)
        c.emit(f"\\node[font=\\hand\\tiny, text=inkMuted] at ({gx + 0.28:.3f}, 5.71) {{Py}};")
        gx += 0.59
        # Red torch.cat alloc slice
        c.sketchy_box(
            gx, 5.48, 0.42, 0.46, stroke="redStroke", fill="redWash",
            hachure_color="redHach", hachure_spacing=0.10, hachure_opacity=0.50, lw=0.68, chamfer=0.02,
        )
        c.emit(f"\\node[font=\\ttfamily\\tiny, text=redStroke] at ({gx + 0.21:.3f}, 5.71) {{cat}};")
        gx += 0.45
        # Tiny blue GPU 0.3ms compute sliver
        c.sketchy_box(gx, 5.48, 0.14, 0.46, stroke="blueStroke", fill="blueHach", lw=0.65, chamfer=0.0)
        gx += 0.17
    # Eager target verification block
    c.sketchy_box(
        gx + 0.04, 5.48, 2.28, 0.46,
        stroke="blueStroke", fill="blueWash", hachure_color="blueHach",
        hachure_spacing=0.14, hachure_opacity=0.35, lw=0.78,
    )
    c.emit(
        f"\\node[font=\\hand\\tiny, text=inkDark] at ({gx + 1.18:.3f}, 5.71) {{Eager Verify (22.3\\,ms)}};"
    )
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=redStroke] at (1.88, 5.23) "
        r"{700+ Python launches \& 56 \texttt{torch.cat}/tok $\Rightarrow T_{\text{draft}}\!\approx\!15.4$\,ms ($c\!=\!0.69,\; 0.76\times$ slower!)};"
    )

    # Row 2: Proposed StaticCache + CUDA Graph Gantt Bar
    c.emit(
        r"\node[anchor=east, align=right, font=\hand\bfseries\tiny, text=greenStroke] at (1.76, 4.62) "
        r"{Ours: $O(1)$\\[-1.5pt]\texttt{Static}+Graph};"
    )
    c.sketchy_box(
        1.88, 4.38, 1.18, 0.48,
        stroke="greenStroke", fill="greenWash", hachure_color="greenHach",
        hachure_spacing=0.12, hachure_opacity=0.45, lw=0.88,
    )
    c.emit(r"\node[font=\hand\tiny, text=inkDark] at (2.47, 4.62) {Draft $\times K$};")

    c.sketchy_box(
        3.12, 4.38, 1.32, 0.48,
        stroke="blueStroke", fill="blueWash", hachure_color="blueHach",
        hachure_spacing=0.12, hachure_opacity=0.45, lw=0.88,
    )
    c.emit(r"\node[font=\hand\tiny, text=inkDark] at (3.78, 4.62) {Verify $(K\!+\!1)$};")

    # Double-headed saved wall-clock speedup arrow!
    c.sketchy_arrow(4.56, 4.62, 9.02, 4.62, color="greenStroke", lw=1.00, head_len=0.15, both_ends=True)
    c.highlighter_swipe(5.15, 4.72, 3.30, h=0.23, color="hlGreen", opacity=0.55)
    c.emit(
        r"\node[font=\hand\bfseries\tiny, text=greenStroke] at (6.80, 4.84) "
        r"{$3.47\times$ Faster! ($123.5$\,tok/s)};"
    )
    c.emit(
        r"\node[font=\hand\tiny, text=inkMuted] at (6.80, 4.38) "
        r"{Zero Python dispatch, zero \texttt{cudaMalloc}};"
    )

    # ==================== BOTTOM HALF (b): STATIC KV TAPE & CAUSAL MASK (y: 0.0 .. 3.90) ====================
    c.highlighter_swipe(0.10, 3.66, 7.25, h=0.25, color="hlBlue", opacity=0.45)
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\scriptsize, text=inkDark] at (0.12, 3.79) "
        r"{(b) Zero-Copy $O(1)$ Cursor Rewind \& Causal Attention Mask};"
    )
    c.emit(
        r"\node[anchor=west, font=\hand\tiny, text=inkMuted] at (0.14, 3.44) "
        r"{Pre-allocated fixed-address KV tape $[1, H_{kv}, L_{\max}, D_h]$ (permanent \texttt{data\_ptr}):};"
    )

    # 7 Physical KV-Cache Tape Slots across x = 0.16 .. 9.06, y = 2.52 .. 3.24
    slots = [
        (0.16, 1.32, "$x_{1:L-1}$", "Prefix", "blueStroke", "blueWash", None),
        (1.48, 1.08, "$x_L$", "Anchor", "blueStroke", "blueWash", None),
        (2.56, 1.14, "$\\hat{x}_{L+1}$", "$\\checkmark$ Acc", "greenStroke", "greenWash", "greenHach"),
        (3.70, 1.14, "$\\hat{x}_{L+2}$", "$\\checkmark$ Acc", "greenStroke", "greenWash", "greenHach"),
        (4.84, 1.14, "$\\hat{x}_{L+3}$", "$\\times$ Stale", "redStroke", "redWash", "redHach"),
        (5.98, 1.14, "$\\hat{x}_{L+4}$", "$\\times$ Stale", "redStroke", "redWash", "redHach"),
        (7.12, 1.94, "Free $\\dots L_{\\max}$", "(No alloc)", "inkMuted", "white", None),
    ]
    for idx, (sx, sw, top_t, bot_t, st, fl, hc) in enumerate(slots):
        is_free = idx == 6
        c.sketchy_box(
            sx, 2.52, sw, 0.72,
            stroke=st, fill=fl,
            hachure_color=hc, hachure_spacing=0.13,
            hachure_opacity=0.45 if st == "redStroke" else 0.25,
            lw=0.82, dashed=is_free, chamfer=0.0,
        )
        tcol = "redStroke" if st == "redStroke" else ("inkMuted" if is_free else "inkDark")
        scol = "greenStroke" if st == "greenStroke" else tcol
        c.emit(f"\\node[font=\\scriptsize, text={tcol}] at ({sx + sw/2:.3f}, 3.00) {{{top_t}}};")
        c.emit(f"\\node[font=\\hand\\tiny, text={scol}] at ({sx + sw/2:.3f}, 2.70) {{{bot_t}}};")

    # Hand-drawn bookmark flag & bouncy curved O(1) cursor rewind arrow!
    # Old cursor at x = 7.12 rewinding to x = 4.84
    c.sketchy_line(7.12, 2.48, 7.12, 2.18, color="redStroke", lw=0.80, dashed=True, double=False)
    c.emit(r"\node[font=\hand\tiny, text=redStroke] at (7.56, 2.26) {old cursor};")
    c.sketchy_arrow(7.06, 2.24, 4.92, 2.24, bend=0.22, color="greenStroke", lw=1.05, head_len=0.16)
    c.sketchy_arrow(4.84, 1.98, 4.84, 2.48, color="greenStroke", lw=1.05, head_len=0.14)

    # Bottom Left: Hand-sketched sticky-note callout (x: 0.16 .. 4.45, y: 0.16 .. 1.92)
    c.sketchy_box(
        0.16, 0.18, 4.30, 1.72,
        stroke="amberStroke", fill="amberWash", fill_opacity=0.88, lw=0.85,
    )
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\scriptsize, text=inkDark] at (0.30, 1.66) "
        r"{$O(1)$ Bookmark Rewind:};"
    )
    c.emit(
        r"\node[anchor=west, font=\ttfamily\bfseries\tiny, text=greenStroke] at (0.30, 1.32) "
        r"{cache\_len = L\_new - 1};"
    )
    c.emit(
        r"\node[anchor=west, align=left, font=\hand\tiny, text=inkDark] at (0.30, 0.68) "
        r"{$\bullet$ Integer write only (no \texttt{.crop()} copy)\\[1.5pt]"
        r"$\bullet$ Static shapes $(1,1)$ \& $(1,K\!+\!1)$\\[1.5pt]"
        r"$\bullet$ Stale KV overwritten next round!};"
    )

    # Bottom Right: Visual 4x6 Causal Attention Mask Grid (x: 4.72 .. 9.06, y: 0.18 .. 1.92)
    c.sketchy_box(4.72, 0.18, 4.34, 1.72, stroke="inkMuted", fill="white", lw=0.80)
    c.emit(
        r"\node[anchor=west, font=\hand\bfseries\tiny, text=blueStroke] at (4.84, 1.70) "
        r"{Next-Round Causal Mask Matrix:};"
    )
    # Draw 3 query rows x 6 KV columns mini matrix at x0=4.96, y0=0.46
    mx0, my0 = 4.96, 0.42
    cw, ch = 0.34, 0.32
    # 6 columns: [P, L, +1, +2, S3, S4]; 3 rows: next round queries at pos L+3, L+4, L+5?
    # Wait: on next round, cache_position starts at L+2 (resumed anchor y), attending ONLY to cols <= current pos,
    # while stale slots > cache_position are masked out! Let's show 3 rows for positions L, L+1, L+2 vs 6 buffer cols!
    col_hdrs = ["P", "L", "1", "2", "S3", "S4"]
    for c_idx, chdr in enumerate(col_hdrs):
        hcol = "redStroke" if c_idx >= 4 else "inkMuted"
        c.emit(
            f"\\node[font=\\ttfamily\\tiny, text={hcol}] at ({mx0 + c_idx * cw + cw/2:.3f}, {my0 + 3 * ch + 0.13:.3f}) {{{chdr}}};"
        )
    for r_idx in range(3):
        # r_idx = 0 (top row: query at L), 1 (query at L+1), 2 (bottom row: query at L+2)
        ry = my0 + (2 - r_idx) * ch
        max_valid_col = 1 + r_idx  # row 0 -> cols 0..1; row 1 -> cols 0..2; row 2 -> cols 0..3
        for c_idx in range(6):
            cx = mx0 + c_idx * cw
            if c_idx <= max_valid_col:
                c.sketchy_box(
                    cx, ry, cw, ch, stroke="greenStroke", fill="greenWash",
                    hachure_color="greenHach", hachure_spacing=0.10, hachure_opacity=0.45,
                    lw=0.55, double=False, chamfer=0.0,
                )
            elif c_idx >= 4:
                # Stale columns S3, S4 blocked!
                c.sketchy_box(
                    cx, ry, cw, ch, stroke="redStroke", fill="redWash",
                    lw=0.55, double=False, chamfer=0.0,
                )
                c.emit(
                    f"\\node[font=\\tiny, text=redStroke] at ({cx + cw/2:.3f}, {ry + ch/2:.3f}) {{$\\times$}};"
                )
            else:
                c.sketchy_box(
                    cx, ry, cw, ch, stroke="grayHach", fill="grayWash",
                    lw=0.50, double=False, chamfer=0.0,
                )

    c.emit(
        r"\node[anchor=west, align=left, font=\hand\tiny, text=inkDark] at (7.08, 0.96) "
        r"{Mask blocks\\[1pt]\color{redStroke}$\text{pos} > \text{cursor}$\\[2pt]"
        r"\color{inkMuted}($<3\!\times\!10^{-8}$\\[-1pt]\color{inkMuted}FP32 error)};"
    )

    body = "\n".join(c.lines)
    return PREAMBLE + "\n\\begin{document}\n\\begin{tikzpicture}\n" + body + "\n\\end{tikzpicture}\n\\end{document}\n"


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    report_dir = repo / "report"
    (report_dir / "fig_method_overview.tex").write_text(build_fig_method_overview(), encoding="utf-8")
    (report_dir / "fig_kv_architecture.tex").write_text(build_fig_kv_architecture(), encoding="utf-8")
    print("Wrote hand-drawn TikZ sources to", report_dir)


if __name__ == "__main__":
    main()
