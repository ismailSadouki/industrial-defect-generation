import json
from pathlib import Path

from PIL import Image, ImageDraw


RESULTS = Path("evaluation/results/memorization_metrics.json")
OUTPUT = Path("visualizations/memorization")
GENERATORS = ["vae_20", "ddpm_20", "vae_100", "ddpm_100"]


def load_rgb(path):
    return Image.open(path).convert("RGB").resize(
        (192, 192), Image.Resampling.BICUBIC
    )


def main():
    with RESULTS.open() as f:
        results = json.load(f)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for generator in GENERATORS:
        pairs = results["generators"][generator]["top_10_closest_pairs"]

        width = 420
        row_height = 240
        sheet = Image.new(
            "RGB", (width, row_height * len(pairs)), "white"
        )
        draw = ImageDraw.Draw(sheet)

        for i, pair in enumerate(pairs):
            y = i * row_height

            generated = load_rgb(pair["generated_path"])
            real = load_rgb(pair["real_train_path"])

            sheet.paste(generated, (0, y + 30))
            sheet.paste(real, (210, y + 30))

            draw.text(
                (5, y + 5),
                "{} | {} | distance={:.5f}".format(
                    generator, pair["class"], pair["distance"]
                ),
                fill="black",
            )
            draw.text((5, y + 225), "Generated", fill="black")
            draw.text((215, y + 225), "Nearest real train", fill="black")

        output_path = OUTPUT / "{}_top_pairs.png".format(generator)
        sheet.save(output_path)
        print("Saved:", output_path)


if __name__ == "__main__":
    main()
