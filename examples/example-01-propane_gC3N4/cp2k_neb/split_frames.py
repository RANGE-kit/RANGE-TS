import ase.io

def split_trajectory(input_file: str, output_prefix: str = "frame") -> None:
    """
    Read a trajectory file and save each frame as an individual .xyz file.

    Args:
        input_file:    Path to the input trajectory file.
        output_prefix: Prefix for output filenames (default: 'frame').
    """
    print(f"Reading trajectory from '{input_file}'...")
    frames = ase.io.read(input_file, index=":")

    n = len(frames)
    print(f"Found {n} frame(s). Writing individual files...")

    for i, atoms in enumerate(frames):
        output_file = f"{output_prefix}-{i}.xyz"
        ase.io.write(output_file, atoms)
        print(f"  Wrote {output_file}")

    print(f"Done. {n} file(s) saved.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Split a trajectory into individual .xyz files."
    )
    parser.add_argument(
        "input_file",
        help="Path to the input trajectory file (any format ASE can read).",
    )
    parser.add_argument(
        "--prefix",
        default="frame",
        help="Prefix for output filenames (default: 'frame').",
    )
    args = parser.parse_args()

    split_trajectory(args.input_file, args.prefix)
