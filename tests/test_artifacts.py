import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.artifacts import fetch


class ArtifactTests(unittest.TestCase):
    def test_unsafe_archive_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "unsafe.zip"
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr("../escaped.txt", b"fixture")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "files": {"../escaped.txt": {"sha256": hashlib.sha256(b"fixture").hexdigest()}},
            }))
            with patch("scripts.artifacts.MANIFEST", manifest):
                with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
                    fetch(archive)

    def test_corrupt_archive_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "corrupt.zip"
            archive.write_bytes(b"fixture")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"sha256": "0" * 64}))
            with patch("scripts.artifacts.MANIFEST", manifest):
                with self.assertRaisesRegex(ValueError, "Archive checksum mismatch"):
                    fetch(archive)


if __name__ == "__main__":
    unittest.main()
