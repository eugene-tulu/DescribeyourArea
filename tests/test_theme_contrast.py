"""Contrast and theme-coherence tests for the single paper dossier theme.

One theme serves the public site, the studio, the Evidence Room and the reviewer
page: warm paper, dark ink, one moss accent. The tests check the palette floors,
the lightness ordering (light ground, dark ink) and that no dark-theme utility
class from the old app survives anywhere in the client.
"""

import re
import unittest
from pathlib import Path

CLIENT = Path(__file__).resolve().parents[1] / "client"
CSS = (CLIENT / "app" / "globals.css").read_text()
TSX = [
    path for path in CLIENT.rglob("*.tsx")
    if "node_modules" not in path.parts and ".next" not in path.parts
]

CONTEXT_SURFACES = {
    "void": ("#F4F0E6", "the paper ground"),
    "surface": ("#FCFAF4", "a card surface"),
    "raised": ("#FFFFFF", "a raised surface"),
}

FLOORS = {
    "--ink": 7.0,
    "--ink-2": 4.5,
    "--ink-3": 4.5,
    "--accent": 4.5,
    "--caution": 4.5,
}

FORBIDDEN = [
    "text-white",
    "text-slate-100",
    "text-slate-200",
    "text-slate-300",
    "text-slate-400",
    "text-slate-500",
    "text-gray-300",
    "text-gray-400",
    "bg-slate-900",
    "bg-slate-950",
    "bg-slate-800",
    "bg-black/20",
    "bg-white/10",
]


def _channel(value: int) -> float:
    value = value / 255
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    red, green, blue = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _channel(red) + 0.7152 * _channel(green) + 0.0722 * _channel(blue)


def contrast(foreground: str, background: str) -> float:
    a, b = luminance(foreground), luminance(background)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def token(name: str) -> str:
    seen: set[str] = set()
    current = name
    for _ in range(8):
        match = re.search(rf"^\s*{re.escape(current)}:\s*([^;]+);", CSS, re.M)
        if not match:
            raise AssertionError(f"{current} is not declared in globals.css")
        value = match.group(1).strip()
        if value.startswith("#"):
            return value
        alias = re.findall(r"var\((--[a-z0-9-]+)\)", value)
        if not alias or alias[0] in seen:
            raise AssertionError(f"{current} resolves to {value!r}, which is not a colour")
        seen.add(current)
        current = alias[0]
    raise AssertionError(f"{name} is aliased too deeply to resolve")


class PaletteContrastTests(unittest.TestCase):
    def test_every_text_token_clears_its_floor_on_every_surface(self):
        for name, floor in FLOORS.items():
            colour = token(name)
            for surface_name, (surface, why) in CONTEXT_SURFACES.items():
                with self.subTest(token=name, surface=surface_name):
                    ratio = contrast(colour, surface)
                    self.assertGreaterEqual(
                        ratio, floor,
                        f"{name} ({colour}) on {why} ({surface}) is {ratio:.2f}:1, "
                        f"below the {floor}:1 floor",
                    )

    def test_the_ground_is_paper_not_night(self):
        self.assertGreater(luminance(token("--void")), 0.7,
                           "the ground is no longer the paper surface this theme assumes")
        self.assertLess(luminance(token("--ink")), 0.05,
                        "body ink must stay dark on the paper ground")

    def test_the_three_surfaces_are_ordered(self):
        grounds = [luminance(token(n)) for n in ("--void", "--surface", "--raised")]
        self.assertTrue(grounds[0] < grounds[1] < grounds[2],
                        f"surfaces are not ordered void < surface < raised: {grounds}")

    def test_ink_hierarchy_ascends_on_paper(self):
        steps = [luminance(token(n)) for n in ("--ink", "--ink-2", "--ink-3")]
        self.assertEqual(steps, sorted(steps),
                         f"body ink must be darkest and labels lightest: {steps}")

    def test_caution_is_distinguishable_from_body_ink(self):
        self.assertNotEqual(token("--caution"), token("--ink-2"))


class MarkupThemeTests(unittest.TestCase):
    def test_no_dark_theme_ink_classes_survive(self):
        found = {}
        for path in TSX:
            text = path.read_text(encoding="utf-8")
            for cls in FORBIDDEN:
                if cls in text:
                    found[f"{path.relative_to(CLIENT)}:{cls}"] = text.count(cls)
        self.assertEqual(found, {}, f"unreadable on a light ground: {found}")

    def test_every_text_ink_utility_is_declared(self):
        allowed = {"text-ink", "text-ink-2", "text-ink-3"}
        bad = set()
        for path in TSX:
            used = set(re.findall(r"\btext-ink(?:-\d+)?\b", path.read_text(encoding="utf-8")))
            bad.update(used - allowed)
        self.assertEqual(bad, set(), f"undeclared text utilities: {bad}")

    def test_figures_use_tabular_monospaced_numbers(self):
        self.assertIn(".fig", CSS)
        self.assertIn("font-variant-numeric: tabular-nums", CSS)

    def test_modelled_and_unconfirmed_have_their_own_treatment(self):
        for status in ("observed", "derived", "modelled", "unconfirmed"):
            with self.subTest(status=status):
                self.assertIn(f".status-{status}", CSS)
        self.assertIn("var(--caution)", CSS)

    def test_one_theme_has_no_second_dark_block(self):
        self.assertIn("color-scheme: light", CSS)
        self.assertNotIn("#06080a", CSS.lower())
        self.assertNotIn("Satellite night", CSS)


if __name__ == "__main__":
    unittest.main()
