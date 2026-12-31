import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image, ImageDraw
from data_pipeline.dataset import DefectDataset


CLASSES = [
    "No Defect", "Spaghetti", "Stringing",
    "Warping", "Layer Shifting", "Under Extrusion",
]

GENERATORS = [
    ("Real test", None),
    ("CVAE-20", "synth/full/vae_20"),
    ("ResCVAE-20", "synth/rescvae_20"),
    ("DDPM-20", "synth/full/ddpm_20"),
    ("CVAE-100", "synth/full/vae_100"),
    ("DDPM-100", "synth/full/ddpm_100"),
]

N = 8
SIZE = 64
GAP = 5
LEFT = 125
TOP = 35
random.seed(42)


def tensor_to_image(tensor):
    array = ((tensor.clamp(-1, 1) + 1) * 127.5)
    array = array.byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(array)


def main():
    dataset = DefectDataset(
        list_file="data_prep/test.csv",
        data_root="data",
        classes_file="configs/classes.json",
        image_size=64,
    )

    real_by_class = {i: [] for i in range(len(CLASSES))}

    for index in range(len(dataset)):
        image, label = dataset[index]
        label = int(label)
        if len(real_by_class[label]) < N:
            real_by_class[label].append(tensor_to_image(image))

    for class_id, images in real_by_class.items():
        if len(images) < N:
            raise ValueError(
                f"Not enough real test images for {CLASSES[class_id]}"
            )

    row_height = SIZE + GAP
    section_height = len(GENERATORS) * row_height + 30
    width = LEFT + N * (SIZE + GAP) + GAP
    height = TOP + len(CLASSES) * section_height

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    y = TOP

    for class_id, class_name in enumerate(CLASSES):
        draw.text((GAP, y + 5), class_name, fill="black")
        y += 25

        for row_name, directory in GENERATORS:
            draw.text((GAP, y + 20), row_name, fill="black")

            if directory is None:
                images = real_by_class[class_id]
            else:
                folder = Path(directory) / class_name
                paths = sorted(folder.glob("*.png"))

                if len(paths) < N:
                    raise ValueError(f"Not enough images in {folder}")

                selected = random.sample(paths, N)
                images = [
                    Image.open(path).convert("RGB").resize((SIZE, SIZE))
                    for path in selected
                ]

            for col, image in enumerate(images):
                x = LEFT + col * (SIZE + GAP)
                canvas.paste(image.resize((SIZE, SIZE)), (x, y))

            y += row_height

        y += 5

    output = Path("visualizations/generator_comparison.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print("Saved:", output.resolve())


if __name__ == "__main__":
    main()
