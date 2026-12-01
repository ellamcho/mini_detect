"""A drawing of one event that shows what the three detection parameters measure."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

# One colour per parameter, also used for its label in the form beside the drawing.
WINDOW_COLOR = "#1c7ed6"
STEP_COLOR = "#2b8a3e"
SEARCH_COLOR = "#e8590c"
PEAK_COLOR = "#e03131"


def checks(window_size: int, sample_step: int) -> list:
    """Where in the decay window the trace is checked, in samples from its start."""
    return list(range(0, max(int(window_size), 1), max(int(sample_step), 1)))


class ParameterSchematic(QWidget):
    """An idealised event with the decay window, the points checked inside it and
    the stretch searched for the peak drawn to scale with one another."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._window, self._step, self._search = 60, 15, 5
        self._inward = True
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip(
            "How an event is found. The trace is checked at each green dot inside the "
            "decay window; the window counts when every dot is closer to baseline "
            "than the one before it. The event's peak is then the most extreme point "
            "in the peak-search stretch at the start of the window.")

    def sizeHint(self):
        return QSize(300, 220)

    def minimumSizeHint(self):
        return QSize(260, 220)

    def set_values(self, window_size: int, sample_step: int, search: int, inward: bool):
        values = (int(window_size), int(sample_step), int(search))
        if values != (self._window, self._step, self._search) or inward != self._inward:
            self._window, self._step, self._search = values
            self._inward = bool(inward)
            self.update()

    # ----------------------------------------------------------------- geometry

    def _layout(self):
        """Pixel positions of everything, so the drawing and the tests agree."""
        w, h = self.width(), self.height()
        left, right = 14.0, w - 14.0
        x0 = left + 0.20 * (right - left)          # start of the decay window
        x1 = left + 0.90 * (right - left)          # its end
        span = x1 - x0
        per_sample = span / max(self._window, 1)
        top, bottom = 50.0, h - 68.0               # room for labels above and below
        baseline, extreme = (top + 6, bottom) if self._inward else (bottom - 6, top)
        search_end = x0 + min(self._search * per_sample, span * 1.1)
        tau = 0.33 * span
        rise = 0.10 * span

        def depth(x, peak_x):
            """How far the event is from baseline at x, as a fraction of its peak."""
            if x <= peak_x - rise:
                return 0.0
            if x < peak_x:   # the fast rising phase
                return 0.5 - 0.5 * math.cos(math.pi * (x - (peak_x - rise)) / rise)
            return math.exp(-(x - peak_x) / tau)

        dots = [x0 + offset * per_sample for offset in checks(self._window, self._step)]
        # A window starts as early as its first point is still further from baseline
        # than its second: late in the rising phase, just before the peak, which is
        # why the peak is looked for a little after the start.
        lead = min(0.03 * span, 0.5 * (search_end - x0))
        while (len(dots) > 1 and lead > 0.2
               and depth(x0, x0 + lead) <= depth(dots[1], x0 + lead)):
            lead *= 0.7
        peak_x = x0 + lead

        def y_at(x):
            return baseline + (extreme - baseline) * depth(x, peak_x)
        return {"left": left, "right": right, "x0": x0, "x1": x1, "baseline": baseline,
                "extreme": extreme, "search_end": search_end, "peak_x": peak_x,
                "y_at": y_at, "dots": dots, "top": top, "bottom": bottom}

    # ------------------------------------------------------------------ drawing

    def paintEvent(self, _event):
        g = self._layout()
        y_at = g["y_at"]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        text = self.palette().windowText().color()
        faint = QColor(text)
        faint.setAlpha(70)
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 8.0))
        painter.setFont(font)
        line_height = painter.fontMetrics().height()
        above = self._inward   # brackets go on the side away from the event

        # Baseline, dashed, and the event itself.
        painter.setPen(QPen(faint, 1, Qt.DashLine))
        painter.drawLine(QPointF(g["left"], g["baseline"]), QPointF(g["right"], g["baseline"]))
        path = QPainterPath(QPointF(g["left"], y_at(g["left"])))
        x = g["left"]
        while x <= g["right"]:
            path.lineTo(QPointF(x, y_at(x)))
            x += 1.0
        painter.setPen(QPen(text, 1.6))
        painter.drawPath(path)

        # Peak-search stretch: a tinted band from the start of the window.
        band = QColor(SEARCH_COLOR)
        band.setAlpha(45)
        low, high = sorted((g["baseline"], g["extreme"]))
        painter.fillRect(QRectF(g["x0"], low - 8, g["search_end"] - g["x0"], high - low + 16),
                         band)

        # Decay window: a bracket on the far side of the baseline.
        y_window = g["top"] - 18 if above else g["bottom"] + 18
        self._bracket(painter, g["x0"], g["x1"], y_window, QColor(WINDOW_COLOR),
                      toward=1 if above else -1)
        self._label(painter, f"Decay window  {self._window}", (g["x0"] + g["x1"]) / 2,
                    y_window - (6 + line_height if above else -6), QColor(WINDOW_COLOR))

        # The points that are checked, and the spacing between the first two.
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(STEP_COLOR))
        spacing = g["dots"][1] - g["dots"][0] if len(g["dots"]) > 1 else 100.0
        radius = min(3.6, max(0.4 * spacing, 1.0))
        for x in g["dots"]:
            painter.drawEllipse(QPointF(x, y_at(x)), radius, radius)
        y_step = g["bottom"] + 14 if above else g["top"] - 14
        if len(g["dots"]) > 1:
            a, b = g["dots"][0], g["dots"][1]
            self._bracket(painter, a, b, y_step, QColor(STEP_COLOR), toward=-1 if above else 1)
            painter.setPen(QPen(QColor(STEP_COLOR), 1, Qt.DotLine))
            for x in (a, b):
                painter.drawLine(QPointF(x, y_at(x)), QPointF(x, y_step))
        self._label(painter, f"Sample step  {self._step}", g["x0"],
                    y_step + (5 if above else -5 - line_height), QColor(STEP_COLOR),
                    align=Qt.AlignLeft)

        # The peak: the most extreme point inside the search stretch.
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(PEAK_COLOR))
        painter.drawEllipse(QPointF(g["peak_x"], g["extreme"]), 4.4, 4.4)
        self._label(painter, f"Peak search  {self._search}", g["x0"],
                    y_step + (5 + line_height if above else -5 - 2 * line_height),
                    QColor(SEARCH_COLOR), align=Qt.AlignLeft)

        painter.setPen(text)
        painter.drawText(QRectF(0, self.height() - line_height - 2, self.width(), line_height),
                         Qt.AlignCenter, "Each dot must be nearer baseline than the last.")
        painter.end()

    @staticmethod
    def _bracket(painter, x_from, x_to, y, color, toward):
        """A horizontal line with short ends pointing `toward` the trace (+1 down)."""
        painter.setPen(QPen(color, 1.6))
        painter.drawLine(QPointF(x_from, y), QPointF(x_to, y))
        for x in (x_from, x_to):
            painter.drawLine(QPointF(x, y), QPointF(x, y + 5 * toward))

    def _label(self, painter, text, x, y, color, align=Qt.AlignHCenter):
        painter.setPen(color)
        width = painter.fontMetrics().horizontalAdvance(text) + 4
        left = x if align == Qt.AlignLeft else x - width / 2
        left = min(max(left, 2), self.width() - width - 2)
        painter.drawText(QRectF(left, y, width, painter.fontMetrics().height()),
                         Qt.AlignLeft | Qt.AlignVCenter, text)
