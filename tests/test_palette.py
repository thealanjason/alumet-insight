import ast
import unittest
from pathlib import Path

import palette
from backend.metrics import DeviceClass


class TestPalette(unittest.TestCase):
    def test_device_class_tables_cover_every_class(self):
        expected = {cls.value for cls in DeviceClass}
        self.assertEqual(set(palette.DEVICE_CLASS_COLORS_DARK), expected)
        self.assertEqual(set(palette.DEVICE_CLASS_COLORS_LIGHT), expected)

    def test_device_class_members_find_string_keys(self):
        for cls in DeviceClass:
            self.assertIn(cls, palette.DEVICE_CLASS_COLORS_LIGHT)

    def test_palette_imports_nothing_from_the_project(self):
        tree = ast.parse(Path(palette.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                self.assertNotIn(name.split(".")[0], {"backend", "frontend"})


if __name__ == "__main__":
    unittest.main()
