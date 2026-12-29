import argparse
import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Conditional VAE for defect generation."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/vae.yaml",
    )

    parser.add_argument(
        "--size",
        type=int,
        choices=[20, 100],
        required=True,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from.",
    )

    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    config = load_config(args.config)

    print("CVAE training configuration loaded.")
    print("Dataset size:", args.size)
    print("Epochs:", config["training"]["epochs"])
    print("Batch size:", config["training"]["batch_size"])
    print("Resume checkpoint:", args.resume)


if __name__ == "__main__":
    main()
