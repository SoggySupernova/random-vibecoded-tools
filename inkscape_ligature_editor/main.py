#!/usr/bin/env python3
"""
Ligature Font Editor

Dependencies:
    pip install fonttools

System requirement:
    Inkscape must be installed and available as `inkscape`.

Usage:
    python ligature_font_editor.py
"""

import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen


class Ligature:
    def __init__(
        self,
        lookup_index,
        subtable_index,
        set_index,
        record_index,
        first_glyph,
        components,
        ligature_glyph,
    ):
        self.lookup_index = lookup_index
        self.subtable_index = subtable_index
        self.set_index = set_index
        self.record_index = record_index
        self.first_glyph = first_glyph
        self.components = components
        self.glyph = ligature_glyph

    @property
    def sequence(self):
        return [self.first_glyph] + list(self.components)


class LigatureFontEditor:
    def __init__(self, root):
        self.root = root
        self.root.title("Ligature Font Editor")
        self.root.geometry("1100x700")
        self.root.minsize(850, 550)

        self.font = None
        self.font_path = None
        self.ligatures = []
        self.selected = None
        self.temp_dir = None
        self.inkscape_process = None
        self.watch_thread = None
        self.watch_stop = threading.Event()
        self.svg_path = None
        self.dirty = False
        self.debug_log = []

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=8)
        toolbar.pack(fill="x")

        ttk.Button(
            toolbar,
            text="Open Font…",
            command=self.open_font,
        ).pack(side="left")

        ttk.Button(
            toolbar,
            text="DEBUG GSUB",
            command=self.show_debug_log,
        ).pack(side="left", padx=(8, 0))

        self.export_button = ttk.Button(
            toolbar,
            text="Export Edited Font…",
            command=self.export_font,
            state="disabled",
        )
        self.export_button.pack(side="left", padx=(8, 0))

        self.status = ttk.Label(
            toolbar,
            text="Open a TTF or OTF font.",
        )
        self.status.pack(side="left", padx=18)

        main = ttk.Panedwindow(
            self.root,
            orient="horizontal",
        )
        main.pack(
            fill="both",
            expand=True,
            padx=8,
            pady=(0, 8),
        )

        left = ttk.Frame(main, padding=6)
        right = ttk.Frame(main, padding=6)

        main.add(left, weight=1)
        main.add(right, weight=3)

        self.tree = ttk.Treeview(
            left,
            columns=("sequence", "glyph"),
            show="headings",
            selectmode="browse",
        )

        self.tree.heading(
            "sequence",
            text="Ligature",
        )
        self.tree.heading(
            "glyph",
            text="Glyph",
        )

        self.tree.column(
            "sequence",
            width=180,
            anchor="w",
        )
        self.tree.column(
            "glyph",
            width=170,
            anchor="w",
        )

        scroll = ttk.Scrollbar(
            left,
            orient="vertical",
            command=self.tree.yview,
        )

        self.tree.configure(
            yscrollcommand=scroll.set,
        )

        self.tree.pack(
            side="left",
            fill="both",
            expand=True,
        )

        scroll.pack(
            side="right",
            fill="y",
        )

        self.tree.bind(
            "<<TreeviewSelect>>",
            self._selection_changed,
        )

        self.tree.bind(
            "<Double-1>",
            lambda _e: self.edit_selected(),
        )

        details = ttk.LabelFrame(
            right,
            text="Selected Ligature",
            padding=14,
        )
        details.pack(fill="x")

        self.sequence_var = tk.StringVar(
            value="—",
        )

        self.glyph_var = tk.StringVar(
            value="—",
        )

        ttk.Label(
            details,
            text="Sequence:",
        ).grid(
            row=0,
            column=0,
            sticky="w",
        )

        ttk.Label(
            details,
            textvariable=self.sequence_var,
            font=("TkDefaultFont", 14),
        ).grid(
            row=0,
            column=1,
            sticky="w",
            padx=12,
        )

        ttk.Label(
            details,
            text="Glyph:",
        ).grid(
            row=1,
            column=0,
            sticky="w",
            pady=(8, 0),
        )

        ttk.Label(
            details,
            textvariable=self.glyph_var,
        ).grid(
            row=1,
            column=1,
            sticky="w",
            padx=12,
            pady=(8, 0),
        )

        buttons = ttk.Frame(details)

        buttons.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="w",
            pady=(14, 0),
        )

        ttk.Button(
            buttons,
            text="Edit in Inkscape",
            command=self.edit_selected,
        ).pack(side="left")

        ttk.Button(
            buttons,
            text="Delete Ligature",
            command=self.delete_selected,
        ).pack(
            side="left",
            padx=8,
        )

        self.preview = tk.Canvas(
            right,
            background="#252525",
            highlightthickness=0,
        )

        self.preview.pack(
            fill="both",
            expand=True,
            pady=(12, 0),
        )

        self.preview.bind(
            "<Configure>",
            lambda _e: self._draw_preview(),
        )

    def open_font(self):
        path = filedialog.askopenfilename(
            title="Open font",
            filetypes=[
                ("Font files", "*.ttf *.otf *.TTF *.OTF"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        try:
            new_font = TTFont(path)

            self.font_path = Path(path)

            ligatures = self._extract_ligatures(
                new_font,
            )

        except Exception as exc:
            messagebox.showerror(
                "Could not open font",
                str(exc),
            )
            return

        self._cleanup_temp()

        self.font = new_font
        self.ligatures = ligatures
        self.dirty = False

        self._populate_list()

        self.export_button.configure(
            state="normal",
        )

        self.status.configure(
            text=(
                f"{self.font_path.name} — "
                f"{len(self.ligatures)} ligature substitutions"
            ),
        )

    def _log(self, message):
        self.debug_log.append(
            str(message),
        )

    def _extract_ligatures(self, font):
        """
        Verbosely inspect GSUB and extract ligatures referenced by `liga`.

        The debug log intentionally reports the actual OpenType structure
        encountered rather than assuming a particular font layout.
        """

        self.debug_log = []

        def log(msg=""):
            self._log(msg)

        log("=" * 80)
        log("GSUB / LIGATURE DEBUG LOG")
        log("=" * 80)

        log(
            f"Font: "
            f"{self.font_path if self.font_path else '<not assigned yet>'}"
        )

        log(
            f"Tables present: "
            f"{', '.join(font.keys())}"
        )

        result = []

        if "GSUB" not in font:
            log("ERROR: Font has no GSUB table.")
            return result

        gsub = font["GSUB"].table

        log("")
        log("GSUB table found.")

        log(
            f"GSUB Version: "
            f"{getattr(gsub, 'Version', '<unknown>')}"
        )

        feature_list = getattr(
            gsub,
            "FeatureList",
            None,
        )

        lookup_list = getattr(
            gsub,
            "LookupList",
            None,
        )

        script_list = getattr(
            gsub,
            "ScriptList",
            None,
        )

        log(
            f"ScriptList: "
            f"{'present' if script_list else 'MISSING'}"
        )

        log(
            f"FeatureList: "
            f"{'present' if feature_list else 'MISSING'}"
        )

        log(
            f"LookupList: "
            f"{'present' if lookup_list else 'MISSING'}"
        )

        if not feature_list:
            log("ERROR: No FeatureList.")
            return result

        if not lookup_list:
            log("ERROR: No LookupList.")
            return result

        log("")
        log("--- SCRIPT / LANGUAGE SYSTEMS ---")

        if script_list and script_list.ScriptRecord:
            for sr in script_list.ScriptRecord:
                script_tag = sr.ScriptTag
                script = sr.Script

                log(
                    f"Script: {script_tag}"
                )

                default_lang = getattr(
                    script,
                    "DefaultLangSys",
                    None,
                )

                if default_lang:
                    log(
                        f"  DefaultLangSys: "
                        f"RequiredFeatureIndex="
                        f"{default_lang.ReqFeatureIndex}, "
                        f"FeatureIndices="
                        f"{list(default_lang.FeatureIndex)}"
                    )

                for lr in getattr(
                    script,
                    "LangSysRecord",
                    [],
                ):
                    lang = lr.LangSys

                    log(
                        f"  LangSys: {lr.LangSysTag} "
                        f"RequiredFeatureIndex="
                        f"{lang.ReqFeatureIndex}, "
                        f"FeatureIndices="
                        f"{list(lang.FeatureIndex)}"
                    )
        else:
            log("No ScriptRecords found.")

        log("")
        log("--- FEATURE RECORDS ---")

        liga_feature_records = []

        for fi, feature_record in enumerate(
            feature_list.FeatureRecord
        ):
            tag = feature_record.FeatureTag
            feature = feature_record.Feature

            indices = list(
                feature.LookupListIndex,
            )

            log(
                f"FeatureRecord[{fi}]: "
                f"tag={tag!r}, "
                f"LookupListIndex={indices}"
            )

            if tag == "liga":
                liga_feature_records.append(
                    (fi, feature_record),
                )

        log("")

        log(
            f"Found "
            f"{len(liga_feature_records)} "
            f"FeatureRecord(s) tagged 'liga'."
        )

        if not liga_feature_records:
            log(
                "WARNING: There is no FeatureRecord whose "
                "FeatureTag is exactly 'liga'."
            )

            log(
                "This means the apparent 'liga' information may be "
                "represented differently in the font, or the inspected "
                "font may not be the file you expected."
            )

            tags = [
                fr.FeatureTag
                for fr in feature_list.FeatureRecord
            ]

            log(
                f"All feature tags: {tags}"
            )

            return result

        liga_lookup_indices = set()

        for fi, feature_record in liga_feature_records:
            indices = list(
                feature_record.Feature.LookupListIndex,
            )

            log(
                f"liga FeatureRecord[{fi}] "
                f"references lookups: {indices}"
            )

            liga_lookup_indices.update(
                indices,
            )

        log("")

        log(
            f"Unique lookup indices referenced by liga: "
            f"{sorted(liga_lookup_indices)}"
        )

        log(
            f"Total GSUB lookups in LookupList: "
            f"{len(lookup_list.Lookup)}"
        )

        log("")
        log("--- LIGA LOOKUPS ---")

        for lookup_index in sorted(
            liga_lookup_indices
        ):
            if (
                lookup_index < 0
                or lookup_index >= len(lookup_list.Lookup)
            ):
                log(
                    f"Lookup[{lookup_index}]: "
                    f"ERROR - index outside LookupList "
                    f"(length={len(lookup_list.Lookup)})"
                )

                continue

            lookup = lookup_list.Lookup[
                lookup_index
            ]

            log(
                f"Lookup[{lookup_index}]: "
                f"LookupType={lookup.LookupType}, "
                f"SubTableCount={len(lookup.SubTable)}, "
                f"LookupFlag="
                f"{getattr(lookup, 'LookupFlag', '<unknown>')}"
            )

            if lookup.LookupType != 4:
                log(
                    f"  WARNING: lookup {lookup_index} "
                    f"is not type 4. "
                    f"Expected LigatureSubst (type 4)."
                )

                if lookup.LookupType == 7:
                    log(
                        "  This is an ExtensionSubst lookup. "
                        "Inspecting extensions..."
                    )

                    for si, ext in enumerate(
                        lookup.SubTable
                    ):
                        ext_type = getattr(
                            ext,
                            "ExtensionLookupType",
                            None,
                        )

                        ext_subtable = getattr(
                            ext,
                            "ExtSubTable",
                            None,
                        )

                        log(
                            f"  Extension[{si}]: "
                            f"ExtensionLookupType="
                            f"{ext_type}, "
                            f"ExtSubTable="
                            f"{'present' if ext_subtable else 'MISSING'}"
                        )

                        if (
                            ext_type == 4
                            and ext_subtable
                        ):
                            self._extract_ligature_subtable(
                                result,
                                lookup_index,
                                si,
                                ext_subtable,
                                log,
                            )

                continue

            for subtable_index, subtable in enumerate(
                lookup.SubTable
            ):
                self._extract_ligature_subtable(
                    result,
                    lookup_index,
                    subtable_index,
                    subtable,
                    log,
                )

        unique = {}

        for lig in result:
            key = (
                tuple(lig.sequence),
                lig.glyph,
            )

            if key not in unique:
                unique[key] = lig

        result = list(
            unique.values(),
        )

        result.sort(
            key=lambda x: (
                tuple(x.sequence),
                x.glyph,
            ),
        )

        log("")
        log("--- RESULT ---")

        log(
            f"Extracted ligatures: "
            f"{len(result)}"
        )

        for i, lig in enumerate(result):
            log(
                f"  {i + 1}: "
                f"{' + '.join(lig.sequence)} "
                f"-> {lig.glyph} "
                f"(lookup={lig.lookup_index}, "
                f"subtable={lig.subtable_index})"
            )

        log("")
        log("End of log.")
        log("=" * 80)

        return result

    def _extract_ligature_subtable(
            self,
            result,
            lookup_index,
            subtable_index,
            subtable,
            log,
        ):
            log(f"  Subtable[{subtable_index}]: class={type(subtable).__name__}")

            # In fontTools, LigatureSubst tables are parsed into a 'ligatures' dict
            ligatures_dict = getattr(subtable, "ligatures", None)

            if ligatures_dict is None:
                log("    Ligatures dictionary: MISSING")
                return

            log(f"    Ligatures dictionary: present ({len(ligatures_dict)} first-glyphs)")

            for set_index, (first_glyph, records) in enumerate(ligatures_dict.items()):
                log(f"    LigatureSet[{set_index}]: firstGlyph={first_glyph!r}, recordCount={len(records)}")

                for record_index, record in enumerate(records):
                    components = list(getattr(record, "Component", []))
                    lig_glyph = getattr(record, "LigGlyph", None)

                    log(f"      [{record_index}] {first_glyph!r} + {components!r} -> {lig_glyph!r}")

                    if first_glyph is not None and lig_glyph is not None:
                        result.append(
                            Ligature(
                                lookup_index,
                                subtable_index,
                                set_index,
                                record_index,
                                first_glyph,
                                components,
                                lig_glyph,
                            )
                        )

    def show_debug_log(self):
        if not self.debug_log:
            messagebox.showinfo(
                "GSUB Debug Log",
                "Open a font first. "
                "The diagnostic log is generated when the font is opened.",
            )

            return

        win = tk.Toplevel(
            self.root,
        )

        win.title(
            "GSUB Debug Log",
        )

        win.geometry(
            "1000x750",
        )

        text = tk.Text(
            win,
            wrap="none",
            font=("TkFixedFont", 10),
        )

        text.pack(
            side="left",
            fill="both",
            expand=True,
        )

        yscroll = ttk.Scrollbar(
            win,
            orient="vertical",
            command=text.yview,
        )

        yscroll.pack(
            side="right",
            fill="y",
        )

        text.configure(
            yscrollcommand=yscroll.set,
        )

        xscroll = ttk.Scrollbar(
            win,
            orient="horizontal",
            command=text.xview,
        )

        xscroll.pack(
            side="bottom",
            fill="x",
        )

        text.configure(
            xscrollcommand=xscroll.set,
        )

        text.insert(
            "1.0",
            "\n".join(
                self.debug_log,
            ),
        )

        text.configure(
            state="disabled",
        )

        buttons = ttk.Frame(
            win,
            padding=6,
        )

        buttons.pack(
            side="bottom",
            fill="x",
        )

        def save_log():
            path = filedialog.asksaveasfilename(
                parent=win,
                title="Save debug log",
                defaultextension=".txt",
                filetypes=[
                    ("Text files", "*.txt"),
                    ("All files", "*.*"),
                ],
            )

            if path:
                Path(path).write_text(
                    "\n".join(
                        self.debug_log,
                    ),
                    encoding="utf-8",
                )

        ttk.Button(
            buttons,
            text="Save Log…",
            command=save_log,
        ).pack(
            side="left",
        )

        ttk.Button(
            buttons,
            text="Close",
            command=win.destroy,
        ).pack(
            side="right",
        )

    def _populate_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        for i, lig in enumerate(
            self.ligatures
        ):
            self.tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    " + ".join(
                        lig.sequence,
                    ),
                    lig.glyph,
                ),
            )

        if self.ligatures:
            self.tree.selection_set("0")
            self.tree.focus("0")
        else:
            self._clear_selection()

    def _selection_changed(self, _event=None):
        selection = self.tree.selection()

        if not selection:
            self._clear_selection()
            return

        index = int(
            selection[0],
        )

        if index >= len(
            self.ligatures
        ):
            return

        self.selected = self.ligatures[
            index
        ]

        self.sequence_var.set(
            " + ".join(
                self.selected.sequence,
            ),
        )

        self.glyph_var.set(
            self.selected.glyph,
        )

        self.status.configure(
            text=(
                "Double-click the ligature "
                "or use Edit in Inkscape."
            ),
        )

        self._draw_preview()

    def _clear_selection(self):
        self.selected = None

        self.sequence_var.set(
            "—",
        )

        self.glyph_var.set(
            "—",
        )

        self._draw_preview()

    def _glyph_svg(self, glyph_name):
            glyph_set = self.font.getGlyphSet()

            if glyph_name not in glyph_set:
                raise ValueError(
                    f"Glyph {glyph_name!r} is not present."
                )

            # 1. Calculate bounds and tx/ty FIRST
            upm = self.font["head"].unitsPerEm

            if "glyf" in self.font:
                glyph = self.font["glyf"][glyph_name]
                x_min = glyph.xMin
                y_min = glyph.yMin
                x_max = glyph.xMax
                y_max = glyph.yMax
            else:
                from fontTools.pens.boundsPen import BoundsPen
                bounds_pen = BoundsPen(glyph_set)
                glyph_set[glyph_name].draw(bounds_pen)
                if bounds_pen.bounds:
                    (x_min, y_min, x_max, y_max) = bounds_pen.bounds
                else:
                    (x_min, y_min, x_max, y_max) = (0, 0, upm, upm)

            margin = max(100, upm // 10)
            width = max(1, x_max - x_min + margin * 2)
            height = max(1, y_max - y_min + margin * 2)

            tx = margin - x_min
            ty = margin + y_max

            # 2. Draw the path with the transform baked directly into it
            from fontTools.pens.transformPen import TransformPen
            pen = SVGPathPen(glyph_set)

            # Apply the visual coordinate transform (Y-down) right now
            transform_pen = TransformPen(pen, (1, 0, 0, -1, tx, ty))
            glyph_set[glyph_name].draw(transform_pen)

            path = pen.getCommands()

            # 3. Generate a flat SVG with no <g> wrappers
            svg = f"""<?xml version="1.0" encoding="UTF-8"?>
    <svg xmlns="http://www.w3.org/2000/svg"
        width="{width}"
        height="{height}"
        viewBox="0 0 {width} {height}">
    <path id="glyph"
            d="{path}"
            fill="#000000"/>
    </svg>
    """
            return svg

    def edit_selected(self):
        if not self.selected or not self.font:
            return

        if shutil.which("inkscape") is None:
            messagebox.showerror(
                "Inkscape not found",
                "Install Inkscape and make sure the "
                "`inkscape` command works in a terminal.",
            )

            return

        try:
            svg = self._glyph_svg(
                self.selected.glyph,
            )

        except Exception as exc:
            messagebox.showerror(
                "SVG conversion failed",
                str(exc),
            )

            return

        self._cleanup_temp()

        self.temp_dir = tempfile.mkdtemp(
            prefix="ligature-editor-",
        )

        self.svg_path = (
            Path(self.temp_dir)
            / f"{self.selected.glyph}.svg"
        )

        self.svg_path.write_text(
            svg,
            encoding="utf-8",
        )

        try:
            self.inkscape_process = subprocess.Popen(
                [
                    "inkscape",
                    str(self.svg_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        except Exception as exc:
            self._cleanup_temp()

            messagebox.showerror(
                "Could not launch Inkscape",
                str(exc),
            )

            return

        self.status.configure(
            text=(
                f"Editing {self.selected.glyph} — "
                "save the SVG in Inkscape."
            ),
        )

        self.watch_stop.clear()

        self.watch_thread = threading.Thread(
            target=self._watch_svg,
            daemon=True,
        )

        self.watch_thread.start()

    def _watch_svg(self):
        last = (
            self.svg_path.stat().st_mtime_ns,
            self.svg_path.stat().st_size,
        )

        while not self.watch_stop.wait(
            0.4
        ):
            if (
                not self.svg_path
                or not self.svg_path.exists()
            ):
                continue

            try:
                stat = self.svg_path.stat()

            except OSError:
                continue

            current = (
                stat.st_mtime_ns,
                stat.st_size,
            )

            if current != last:
                last = current

                self.root.after(
                    0,
                    self._svg_saved,
                )

            # if (
            #     self.inkscape_process
            #     and self.inkscape_process.poll()
            #     is not None
            # ):
            #     self.root.after(
            #         350,
            #         self._svg_saved,
            #     )
            #
            #     break

    def _svg_saved(self):
        if (
            not self.svg_path
            or not self.svg_path.exists()
            or not self.selected
        ):
            return

        try:
            self._replace_glyph_from_svg(
                self.selected.glyph,
                self.svg_path,
            )

            self.dirty = True

            self.status.configure(
                text=(
                    f"{self.selected.glyph} "
                    "updated from SVG."
                ),
            )

            self._draw_preview()

        except Exception as exc:
            messagebox.showerror(
                "SVG import failed",
                str(exc),
            )

    def _replace_glyph_from_svg(
            self,
            glyph_name,
            svg_path,
        ):
            if "glyf" not in self.font:
                raise ValueError(
                    "SVG-to-glyph import currently targets "
                    "TrueType/glyf fonts."
                )

            from fontTools.pens.ttGlyphPen import TTGlyphPen
            from fontTools.pens.transformPen import TransformPen
            from fontTools.svgLib.path import SVGPath
            from fontTools.pens.cu2quPen import Cu2QuPen

            glyph_set = self.font.getGlyphSet()

            # Keep original advance and bounds intact
            original_advance = self.font["hmtx"][glyph_name][0]
            original_lsb = self.font["hmtx"][glyph_name][1]

            old = self.font["glyf"][glyph_name]
            upm = self.font["head"].unitsPerEm
            margin = max(100, upm // 10)

            tx = margin - old.xMin
            ty = margin + old.yMax

            pen = TTGlyphPen(glyph_set)
            cu2qu_pen = Cu2QuPen(pen, max_err=1.0)

            transform_pen = TransformPen(
                cu2qu_pen,
                (1, 0, 0, -1, -tx, ty),
            )

            SVGPath(str(svg_path)).draw(transform_pen)

            # Assign the new glyph directly without altering metrics or maxp
            self.font["glyf"][glyph_name] = pen.glyph()
            self.font["hmtx"][glyph_name] = (original_advance, original_lsb)
    def delete_selected(self):
        if (
            not self.selected
            or not self.font
            or "GSUB" not in self.font
        ):
            return

        lig = self.selected

        try:
            lookup = self.font[
                "GSUB"
            ].table.LookupList.Lookup[
                lig.lookup_index
            ]

            subtable = lookup.SubTable[
                lig.subtable_index
            ]

            lig_set = subtable.LigatureSet[
                lig.set_index
            ]

            del lig_set.Ligature[
                lig.record_index
            ]

            if not lig_set.Ligature:
                del subtable.LigatureSet[
                    lig.set_index
                ]

                del subtable.Coverage.glyphs[
                    lig.set_index
                ]

            if not subtable.LigatureSet:
                del lookup.SubTable[
                    lig.subtable_index
                ]

            if not lookup.SubTable:
                del self.font[
                    "GSUB"
                ].table.LookupList.Lookup[
                    lig.lookup_index
                ]

            self.ligatures = (
                self._extract_ligatures(
                    self.font,
                )
            )

            self.dirty = True

            self._populate_list()

            self.status.configure(
                text="Ligature deleted.",
            )

        except Exception as exc:
            messagebox.showerror(
                "Could not delete ligature",
                str(exc),
            )

    def export_font(self):
        if not self.font:
            return

        default_ext = (
            self.font_path.suffix
            if self.font_path
            else ".ttf"
        )

        path = filedialog.asksaveasfilename(
            title="Export edited font",
            defaultextension=default_ext,
            initialfile=(
                self.font_path.stem
                + "-edited"
                + default_ext
                if self.font_path
                else "edited-font.ttf"
            ),
            filetypes=[
                (
                    "TrueType/OpenType font",
                    "*.ttf *.otf",
                ),
                (
                    "All files",
                    "*.*",
                ),
            ],
        )

        if not path:
            return

        try:
            if "head" in self.font:
                self.font[
                    "head"
                ].modified = int(
                    time.time()
                    + 2082844800
                )
            # ADD THIS BLOCK to recalculate the Maximum Profile limits

            self.font.recalcTimestamp = True

            self.font.save(
                path,
            )

            self.dirty = False

            self.status.configure(
                text=(
                    f"Exported: "
                    f"{Path(path).name}"
                ),
            )

            messagebox.showinfo(
                "Export complete",
                f"Saved edited font:\n{path}",
            )

        except Exception as exc:
            messagebox.showerror(
                "Export failed",
                str(exc),
            )

    def _draw_preview(self):
        self.preview.delete(
            "all",
        )

        if (
            not self.selected
            or not self.font
        ):
            self.preview.create_text(
                self.preview.winfo_width()
                // 2,
                self.preview.winfo_height()
                // 2,
                text="Select a ligature",
                fill="#cccccc",
            )

            return

        try:
            from fontTools.pens.boundsPen import BoundsPen

            glyph_set = (
                self.font.getGlyphSet()
            )

            pen = BoundsPen(
                glyph_set,
            )

            glyph_set[
                self.selected.glyph
            ].draw(
                pen,
            )

            if pen.bounds is None:
                raise ValueError(
                    "empty glyph"
                )

            xmin, ymin, xmax, ymax = (
                pen.bounds
            )

            w = max(
                1,
                xmax - xmin,
            )

            h = max(
                1,
                ymax - ymin,
            )

            available_w = max(
                100,
                self.preview.winfo_width()
                - 80,
            )

            available_h = max(
                100,
                self.preview.winfo_height()
                - 100,
            )

            scale = min(
                available_w / w,
                available_h / h,
            )

            font_size = max(
                24,
                min(
                    180,
                    int(70 * scale),
                ),
            )

            self.preview.create_text(
                self.preview.winfo_width()
                // 2,
                self.preview.winfo_height()
                // 2
                - 25,
                text=self.selected.glyph,
                fill="#eeeeee",
                font=(
                    "TkDefaultFont",
                    font_size,
                ),
            )

            self.preview.create_text(
                self.preview.winfo_width()
                // 2,
                self.preview.winfo_height()
                // 2
                + 35,
                text=(
                    f"{w} × {h} font units"
                ),
                fill="#999999",
            )

            self.preview.create_text(
                self.preview.winfo_width()
                // 2,
                self.preview.winfo_height()
                - 30,
                text=(
                    "Edit the actual outline "
                    "in Inkscape."
                ),
                fill="#888888",
            )

        except Exception as exc:
            self.preview.create_text(
                self.preview.winfo_width()
                // 2,
                self.preview.winfo_height()
                // 2,
                text=(
                    "Preview unavailable\n"
                    f"{exc}"
                ),
                fill="#cccccc",
            )

    def _cleanup_temp(self):
        self.watch_stop.set()
        self.inkscape_process = None

        if self.temp_dir:
            shutil.rmtree(
                self.temp_dir,
                ignore_errors=True,
            )

            self.temp_dir = None
            self.svg_path = None

    def _close(self):
        if self.dirty:
            answer = messagebox.askyesnocancel(
                "Unsaved changes",
                "The font has unsaved changes. "
                "Export before closing?",
            )

            if answer is None:
                return

            if answer:
                self.export_font()

        self.watch_stop.set()

        self.root.destroy()


def main():
    root = tk.Tk()

    try:
        root.tk.call(
            "tk",
            "scaling",
            1.15,
        )

    except tk.TclError:
        pass

    LigatureFontEditor(
        root,
    )

    root.mainloop()


if __name__ == "__main__":
    main()
