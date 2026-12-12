import json
import os
import tempfile
import unittest

from PIL import Image

from anylabeling.views.common.converter import run_conversion


class TestRunConversionXlabel2Yolo(unittest.TestCase):


    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.images_dir = os.path.join(self.temp_dir.name, "images")
        self.output_dir = os.path.join(self.temp_dir.name, "out")
        os.makedirs(self.images_dir)
        self.classes_file = os.path.join(self.temp_dir.name, "classes.txt")

        with open(self.classes_file, "w", encoding="utf-8") as f:
            f.write("person\ncar\n")


    def _add_image(self, name, shapes=None):
        Image.new("RGB", (100, 50)).save(os.path.join(self.images_dir, f"{name}.jpg"))

        if shapes is None:
            return
        label_file = os.path.join(self.images_dir, f"{name}.json")

        with open(label_file, "w", encoding="utf-8") as f:
            json.dump({
                "imagePath": f"{name}.jpg",
                "imageWidth": 100,
                "imageHeight": 50,
                "shapes": shapes,
            }, f)

    def _box(self, label, x1, y1, x2, y2):
        return {
            "label": label, 
            "shape_type": "rectangle",
            "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }

    def test_detect_mode_writes_one_yolo_file_per_labeled_image(self):
        self._add_image("a", [self._box("car", 10, 5, 30, 45)])

        run_conversion(
            "xlabel2yolo",
            images=self.images_dir,
            output=self.output_dir,
            classes_file=self.classes_file,
            mode="detect",
        )

        output_file = os.path.join(self.output_dir, "a.txt")

        with open(output_file, encoding="utf-8") as f:
            content = f.read()

        self.assertEqual(content, "1 0.200000 0.500000 0.200000 0.800000\n")


    def test_skip_empty_files_skips_images_without_labels(self):
        self._add_image("a", [self._box("person", 10, 5, 30, 45)])
        self._add_image("b")

        run_conversion(
            "xlabel2yolo",
            images=self.images_dir,
            output=self.output_dir,
            classes_file=self.classes_file,
            mode="detect",
            skip_empty_files=True,
        )

        self.assertEqual(sorted(os.listdir(self.output_dir)), ["a.txt"])


    def test_missing_mode_exits_with_error(self):
        self._add_image("a", [self._box("car", 10, 5, 30, 45)])

        with self.assertRaises(SystemExit) as ctx:
            run_conversion(
                "xlabel2yolo",
                images=self.images_dir,
                output=self.output_dir,
                classes_file=self.classes_file,
            )

        self.assertEqual(ctx.exception.code, 1)