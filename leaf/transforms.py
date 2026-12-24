"""Turn a photo into the numbers the model expects."""

from torchvision import transforms as T

IMAGE_SIZE = 160
# Average colour and spread of ImageNet, which the pretrained model was trained on.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Training photos are changed a little every time (augmentation), so the model
# cannot memorise exact pictures and copes better with new angles and light.
train_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

# Validation, test and real use: no randomness.
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
