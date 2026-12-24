import json
import random

from leaf.data import CLASSES, leaf_id, make_splits, split_groups

FOLDER = "Tomato___healthy"


def test_leaf_map_is_used_when_it_covers_the_photo():
    leaf_map = {"gh_hl 1": ["Tomato___healthy:::7.0"], "gh_hl 2": ["Tomato___healthy:::7.0"]}
    assert leaf_id("a___GH_HL 1.JPG", FOLDER, leaf_map) == leaf_id("b___GH_HL 2.JPG", FOLDER, leaf_map)


def test_leaf_map_entry_for_another_plant_is_ignored():
    leaf_map = {"gh_hl 1": ["Potato___healthy:::7.0"]}
    assert not leaf_id("a___GH_HL 1.JPG", FOLDER, leaf_map).startswith("map:")


def test_leaf_number_in_the_name():
    first = leaf_id("a___GHLB2 Leaf 115.1.JPG", FOLDER, {})
    assert first == leaf_id("b___GHLB2 Leaf 115.3.JPG", FOLDER, {})
    assert first != leaf_id("c___GHLB2 Leaf 116.1.JPG", FOLDER, {})


def test_neighbouring_photos_are_grouped():
    assert leaf_id("a___PSU_CG 2401.JPG", FOLDER, {}) == leaf_id("b___PSU_CG 2402.JPG", FOLDER, {})
    assert leaf_id("a___PSU_CG 2401.JPG", FOLDER, {}) != leaf_id("b___PSU_CG 2501.JPG", FOLDER, {})


def test_groups_are_never_split():
    groups = {f"leaf{i}": [(i, n) for n in range(4)] for i in range(100)}
    result = split_groups(groups, 1000, 0.15, 0.15, random.Random(0))
    leaves = {name: {leaf for leaf, _ in items} for name, items in result.items()}
    assert not leaves["train"] & leaves["test"]
    assert not leaves["train"] & leaves["val"]
    assert not leaves["val"] & leaves["test"]
    assert sum(len(items) for items in result.values()) == 400
    assert 50 <= len(result["test"]) <= 70


def test_make_splits_is_repeatable_and_has_every_class(tmp_path):
    (tmp_path / "leaf-map.json").write_text(json.dumps({}))
    for folder in CLASSES:
        path = tmp_path / "raw" / "color" / folder
        path.mkdir(parents=True)
        for i in range(400):
            (path / f"x___CAM {i:04}.JPG").touch()
    first = make_splits(tmp_path)
    assert first == make_splits(tmp_path)
    for items in first.values():
        assert {label for _, label in items} == set(range(10))
