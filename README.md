# Tomato Leaf Disease Classifier

A PyTorch image classifier that recognises nine tomato leaf problems, plus healthy leaves, from a photo. It comes with a web app that shows which parts of the photo influenced the answer.

![Example photos with Grad-CAM heatmaps](results/gradcam_examples.jpg)

*One random test photo per class, with its heatmap below. Red areas influenced the prediction most.*

## Results

Measured on 1,431 test photos that were not used for training or for choosing the model:

| Model | Accuracy | Macro F1 | File size |
|---|---|---|---|
| Small CNN, trained from scratch (12 epochs) | 90.4% | 0.901 | 0.2 MB |
| **MobileNetV3-Small, fine-tuned from ImageNet (8 epochs)** | **97.1%** | **0.970** | 3.2 MB |

The most common mistake is calling yellow leaf curl virus bacterial spot (8 photos). See the [confusion matrix](results/mobilenet_confusion.png).

### How far to trust these numbers

**The background gives away part of the answer.** A simple classifier that sees only 8 pixels from the edge of each photo, and never the leaf, reaches **53%** accuracy, where random guessing gives about 10%. The photos of each disease were apparently taken in similar conditions, so a model can partly learn the backdrop instead of the disease. Some heatmaps also show attention outside the leaf, such as the first one above.

97.1% therefore describes this dataset, not real farms. Expect lower accuracy on photos taken in a field.

## How it works

1. **Data.** Up to about 1,000 photos per class from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset): 6,485 for training, 1,438 for validation and 1,431 for testing.
2. **Split by leaf, not by photo.** PlantVillage has several photos of each leaf. A random split would put the same leaf in training and test data and inflate the score. The dataset's leaf map keeps those photos together. Where the map has gaps, runs of neighbouring camera numbers are kept together instead, which reduces leakage but cannot rule it out completely.
3. **Augmentation.** Training photos are randomly cropped, flipped, rotated and recoloured.
4. **Transfer learning.** MobileNetV3-Small starts from ImageNet weights, and all its layers are then fine-tuned with AdamW and a one-cycle learning rate.
5. **Model selection.** The epoch with the best validation accuracy is kept. Test data is used only at the end.
6. **Explanation.** Grad-CAM, written with PyTorch hooks, highlights the influential areas.

| File | Purpose |
|---|---|
| `leaf/data.py` | Classes, leaf grouping, splits |
| `leaf/transforms.py` | Augmentation and preprocessing |
| `leaf/models.py` | Both models, saving and loading |
| `leaf/train.py` | Training loop |
| `leaf/evaluate.py` | Test metrics and confusion matrix |
| `leaf/background_check.py` | The edge-pixel experiment |
| `leaf/gradcam.py` | Heatmaps |
| `leaf/predict.py`, `app.py` | Command line and web app |

## Run it

Requires Python 3.10 or newer. The trained model is included, so no training or API key is needed.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

Or from the command line:

```bash
python -m leaf.predict examples/late_blight.jpg
```

## Train it yourself

```bash
python -m leaf.download                                        # about 300 MB, needs git
python -m leaf.train --model mobilenet
python -m leaf.train --model small_cnn --epochs 12 --lr 0.004
python -m leaf.evaluate --model mobilenet
python -m leaf.background_check
```

Each training run took 11 to 16 minutes on a 2-core CPU. A GPU is used automatically if there is one. Results can vary slightly between machines.

Run the tests with `python -m pytest`.

## Limitations and next steps

- It knows only these ten classes, and gives one of them for any picture, even one that isn't a tomato leaf.
- Its confidence can be high when it is wrong. When I uploaded a photo of green mangoes, it answered "Late blight" with 99% confidence. It has no way to say that a photo isn't a tomato leaf.
- Next steps: test on field photos, train on leaves with the background removed or replaced, and add a way to reject photos that aren't tomato leaves.

This is a learning project, not a tool for diagnosing crops.

## Credits

- Photos: PlantVillage, CC BY-SA 3.0. Mohanty, Hughes and Salathé (2016), [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419). The photos in `examples/` and `results/` are under the same licence.
- Pretrained weights: [timm](https://github.com/huggingface/pytorch-image-models).
- Built with AI assistance while I learn computer vision.
