
import shutil
import zipfile
from pathlib import Path
import os


def copy_file(source_path: Path, destination_path: Path) -> None:
    """Copies a file from source to destination."""

    try:
        if source_path.exists():

            destination_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(source_path, destination_path)

            print(
                f"Copied: {source_path.name} -> "
                f"{destination_path.name}"
            )

        else:
            raise FileNotFoundError(
                f"Source file not found: {source_path}"
            )

    except Exception as e:
        print(f"Error copying file: {e}")


def zip_directory(directory_path: Path, zip_file_path: Path) -> None:
    """Creates a ZIP archive without including itself."""

    if not directory_path.is_dir():
        print(f"Directory not found: {directory_path}")
        return

    try:

        zip_file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with zipfile.ZipFile(
            zip_file_path,
            "w",
            zipfile.ZIP_DEFLATED
        ) as zf:

            for root, _, files in os.walk(directory_path):

                for file in files:

                    file_path = Path(root) / file

                    # Prevent the ZIP from including itself.
                    if file_path.resolve() == zip_file_path.resolve():
                        continue

                    archive_path = file_path.relative_to(
                        directory_path
                    )

                    zf.write(file_path, archive_path)

        print(f"ZIP created successfully: {zip_file_path}")

    except Exception as e:
        print(f"Error creating ZIP: {e}")
