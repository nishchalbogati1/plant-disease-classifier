import pytest
import torch
from PIL import Image

from leaf.data import CLASS_NAMES
from leaf.gradcam import grad_cam, overlay
from leaf.models import build_model, load_model, save_model
from leaf.predict import DEFAULT_MODEL, open_image, predict


@pytest.mark.parametrize("name", ["small_cnn", "mobilenet"])
def test_one_score_per_class(name):
    assert build_model(name).eval()(torch.randn(2, 3, 160, 160)).shape == (2, 10)


def test_save_and_load_gives_the_same_answers(tmp_path):
    model = build_model("small_cnn").eval()
    save_model(model, "small_cnn", tmp_path / "m.pt")
    x = torch.randn(1, 3, 160, 160)
    assert torch.allclose(model(x), load_model(tmp_path / "m.pt")(x), atol=0.02)


def test_predictions_are_sorted_probabilities():
    results = predict(build_model("small_cnn").eval(), Image.new("RGB", (300, 200)), top_k=10)
    values = [v for _, v in results]
    assert values == sorted(values, reverse=True)
    assert abs(sum(values) - 1) < 1e-4
    assert {n for n, _ in results} == set(CLASS_NAMES)


def test_grad_cam_matches_photo_size():
    image = Image.effect_noise((300, 200), 80).convert("RGB")
    heatmap = grad_cam(build_model("mobilenet").eval(), image)
    assert heatmap.shape == (200, 300)
    assert 0 <= heatmap.min() and heatmap.max() <= 1
    assert overlay(image, heatmap).size == image.size


def test_phone_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (40, 20)).save(tmp_path / "p.jpg", exif=exif)
    assert open_image(tmp_path / "p.jpg").size == (20, 40)


def test_trained_model_recognises_a_healthy_leaf():
    results = predict(load_model(DEFAULT_MODEL), open_image("examples/healthy.jpg"))
    assert results[0][0] == "Healthy"
