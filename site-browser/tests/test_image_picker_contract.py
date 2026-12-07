# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the physical-board image picker usable and its actions clearly named."""
from html.parser import HTMLParser
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


class ImagePickerParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.image_input = None
        self.image_label = ""
        self._in_image_label = False
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if tag == "input" and attrs.get("id") == "imageFile":
            self.image_input = attrs
        if tag == "label" and attrs.get("for") == "imageFile":
            self._in_image_label = True

    def handle_data(self, data):
        if self._in_image_label:
            self.image_label += data

    def handle_endtag(self, tag):
        if tag == "label":
            self._in_image_label = False


def test_existing_image_picker_opens_device_gallery_and_camera_remains_separate():
    parser = ImagePickerParser()
    parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))

    assert parser.image_input is not None
    assert parser.image_input.get("type") == "file"
    assert "image/*" in parser.image_input.get("accept", "")
    assert "capture" not in parser.image_input
    assert parser.image_label.strip() == "Import image"
    assert "cameraButton" in parser.ids


def test_import_action_is_separate_from_the_later_recognition_action():
    picker_page = (ROOT / "index.html").read_text(encoding="utf-8")
    play_page = (ROOT.parent / "site-play" / "index.html").read_text(encoding="utf-8")

    assert '<button id="importPhoto" type="button" class="import-image-button"' in play_page
    assert '>Import image</button>' in play_page
    assert '<label class="button file" for="imageFile">Import image</label>' in picker_page
    assert '<button id="processButton" class="primary process" disabled>Detect grid and stones</button>' in picker_page
    assert picker_page.index('for="imageFile"') < picker_page.index('id="processButton"')
    assert "Analyze image" not in picker_page


def test_selected_image_is_processed_locally_and_picker_can_reselect_same_file():
    app = (ROOT / "app.js").read_text(encoding="utf-8")

    assert 'ui.imageFile.addEventListener("change",e=>{const file=e.target.files?.[0];e.target.value="";if(file)loadFile(file);});' in app
    assert "URL.createObjectURL(file)" in app
    assert "FormData" not in app
    assert 'apiUrl("/api/predict")' not in app


def test_photo_recognition_gui_does_not_describe_image_selection_as_uploading():
    for source in (ROOT / "index.html", ROOT / "app.js"):
        assert not re.search(
            r"\bupload(?:ed|ing|s)?\b",
            source.read_text(encoding="utf-8"),
            re.IGNORECASE,
        ), source
