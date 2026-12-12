"""Touchscreen controls for raw acquisition batches."""
import tkinter as tk
from tkinter import ttk

from .acquisition import BatchSettings, SensorSettings

SOURCES = {"Kamera": "camera", "Sensor": "sensor", "Kamera + sensor": "both"}
PANEL = "#496a36"
PANEL_BODY = "#7d9c52"
SURROUND = "#e5ece1"
TEXT = "#243620"


class AcquisitionForm(tk.Canvas):
    def __init__(self, parent, roi_size, sensor_available, start, stop):
        super().__init__(parent, width=396, height=336, background=SURROUND, highlightthickness=0)
        self.fields = {}
        self.widgets = []

        self.section("Parameter Akuisisi", 0, 130)
        self.section("Region of Interest (ROI)", 136, 223)
        self.section("Parameter Sensor AS7265x", 229, 336)
        capture_fields = (
            ("Sumber", "mode", "Kamera + sensor" if sensor_available else "Kamera", tuple(SOURCES)),
            ("Label sampel", "label", "", None),
        )
        timing_fields = (
            ("Jumlah pengambilan", "count", "25", None),
            ("Jeda awal (detik)", "delay", "0", None),
            ("Interval (detik)", "interval", "1", None),
        )
        roi_fields = (
            ("Lebar ROI (piksel)", "width", str(roi_size), None),
            ("Tinggi ROI (piksel)", "height", str(roi_size), None),
        )
        sensor_fields = (
            ("Gain (×)", "gain", "64", ("1", "3.7", "16", "64")),
            ("Siklus integrasi", "cycles", "49", None),
            ("Stabilisasi LED (detik)", "stabilization", "3", None),
        )
        self.cards(39, 39, capture_fields)
        self.cards(84, 39, timing_fields)
        self.cards(176, 40, roi_fields)
        self.cards(272, 55, sensor_fields)

        self.start = self.action_button(parent, 43, "Mulai akuisisi", start, "white", PANEL)
        self.stop = self.action_button(parent, 204, "Hentikan", stop, "#5b7748", "white")
        self.stop.configure(state="disabled")

    def rounded_panel(self, x, y, right, bottom, color):
        radius = 6
        self.create_polygon(
            x, y + radius, x, y, x + radius, y, right - radius, y, right, y, right, y + radius,
            right, bottom - radius, right, bottom, right - radius, bottom,
            x + radius, bottom, x, bottom, x, bottom - radius,
            smooth=True, fill=color, outline="",
        )

    def section(self, title, top, bottom):
        self.rounded_panel(0, top, 396, bottom, PANEL_BODY)
        self.create_rectangle(0, top, 396, top + 32, fill=PANEL, outline="")
        self.create_text(198, top + 16, text=title, font=("Arial", 13, "bold"), fill="white")

    def cards(self, y, height, fields):
        width = (396 - (len(fields) + 1) * 8) // len(fields)
        for index, (caption, key, initial, choices) in enumerate(fields):
            x = 8 + index * (width + 8)
            center = x + width // 2
            self.rounded_panel(x, y, x + width, y + height, "white")
            self.create_text(center, y + 9, text=caption, font=("Arial", 8, "bold"), fill=TEXT)
            variable = self.fields[key] = tk.StringVar(self, value=initial)
            if choices:
                normal_state = "readonly"
                widget = ttk.Combobox(self, textvariable=variable, values=choices, state=normal_state,
                                      justify="center", font=("Arial", 9))
            else:
                normal_state = "normal"
                widget = tk.Entry(self, textvariable=variable, justify="center", font=("Arial", 10, "bold"),
                                  borderwidth=0, relief="flat", bg="white", fg=TEXT, highlightthickness=1,
                                  highlightbackground="white", highlightcolor=PANEL_BODY, disabledbackground="white")
            self.create_window(center, y + (height + 15) // 2, window=widget, width=width - 14, height=21)
            self.widgets.append((widget, normal_state))

    def action_button(self, parent, x, text, command, background, foreground):
        button = tk.Button(parent, text=text, command=command, font=("Arial", 11, "bold"), relief="flat",
                           overrelief="groove", borderwidth=0, bg=background, fg=foreground,
                           activebackground=SURROUND, activeforeground=PANEL, disabledforeground="#9ba895",
                           highlightbackground=PANEL, highlightcolor="#fff0a4", highlightthickness=1)
        parent.create_window(x, 403, window=button, anchor="nw", width=150, height=41)
        return button

    def destroy(self):
        self.start.destroy()
        self.stop.destroy()
        super().destroy()
        self.fields.clear()

    def settings(self):
        values = {name: variable.get().strip() for name, variable in self.fields.items()}
        try:
            count, width, height, cycles = (int(values[key]) for key in ("count", "width", "height", "cycles"))
            delay, interval, stabilization, gain = (
                float(values[key]) for key in ("delay", "interval", "stabilization", "gain")
            )
        except ValueError as exc:
            raise ValueError("Masukkan angka yang valid pada parameter akuisisi") from exc
        return BatchSettings(SOURCES[values["mode"]], values["label"], count, delay, interval, width, height,
                             SensorSettings(gain, cycles, stabilization))

    def preview_size(self, fallback):
        try:
            width, height = (int(self.fields[key].get()) for key in ("width", "height"))
            if width > 0 and height > 0:
                return width, height
        except ValueError:
            pass
        return fallback, fallback

    def busy(self, running):
        for widget, normal_state in self.widgets:
            widget.configure(state="disabled" if running else normal_state)
        self.start.configure(state="disabled" if running else "normal")
        self.stop.configure(state="normal" if running else "disabled")
