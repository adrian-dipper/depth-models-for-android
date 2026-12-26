import hashlib
import json
import os
import tempfile
import unittest

import check_dist
from models import MODELS


def write(path, content):
    with open(path, "wb") as file:
        file.write(content)


class CheckDistTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = temporary.name
        self.about = {"version": "1.2.3", "photo": "raccoon.png", "models": []}
        for name in ("raccoon.png", "NOTICE.md", "LICENSE-X.txt"):
            write(self.path(name), name.encode())
        for model in MODELS:
            content = model.encode()
            write(self.path(f"{model}-1.2.3.tflite"), content)
            write(self.path(f"{model}-expected.png"), b"map")
            self.about["models"].append({
                "id": model, "file": f"{model}-1.2.3.tflite", "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(), "expectedMap": f"{model}-expected.png",
                "licenceFile": "LICENSE-X.txt",
            })
        self.finish()

    def path(self, name):
        return os.path.join(self.folder, name)

    def finish(self):
        """Writes the description and the checksums, as make_dist.py does at the end."""
        write(self.path("models.json"), json.dumps(self.about).encode())
        names = sorted(name for name in os.listdir(self.folder) if name != "SHA256SUMS")
        sums = (f"{hashlib.sha256(open(self.path(n), 'rb').read()).hexdigest()}  {n}\n" for n in names)
        write(self.path("SHA256SUMS"), "".join(sums).encode())

    def assert_problem(self, part, version="1.2.3"):
        found = check_dist.problems(self.folder, version)
        self.assertTrue(any(part in problem for problem in found), found)

    def test_a_complete_folder_is_fine(self):
        self.assertEqual(check_dist.problems(self.folder, "1.2.3"), [])

    def test_it_expects_all_models(self):
        self.assertEqual(set(check_dist.MODELS), set(MODELS))
        gone = self.about["models"].pop()
        for name in (gone["file"], gone["expectedMap"]):
            os.remove(self.path(name))
        self.finish()
        self.assert_problem(f"{gone['id']} is missing")

    def test_another_version_is_noticed(self):
        self.assert_problem("version is 1.2.3, not 1.2.4", version="1.2.4")

    def test_a_damaged_model_is_noticed(self):
        write(self.path("zipdepth-1.2.3.tflite"), b"damaged!")
        self.assert_problem("zipdepth-1.2.3.tflite does not have the checksum in models.json")
        self.assert_problem("zipdepth-1.2.3.tflite does not have the checksum in SHA256SUMS")

    def test_a_missing_file_is_noticed(self):
        for name in ("NOTICE.md", "LICENSE-X.txt", "zipdepth-expected.png", "SHA256SUMS"):
            with self.subTest(name):
                with open(self.path(name), "rb") as file:
                    content = file.read()
                os.remove(self.path(name))
                self.assert_problem(f"{name} is missing")
                write(self.path(name), content)

    def test_a_file_that_does_not_belong_there_is_noticed(self):
        write(self.path("notes.txt"), b"private")
        self.finish()
        self.assert_problem("notes.txt does not belong there")

    def test_an_empty_folder_is_one_problem_and_no_crash(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(check_dist.problems(empty, "1.2.3"), ["models.json is missing"])


if __name__ == "__main__":
    unittest.main()
