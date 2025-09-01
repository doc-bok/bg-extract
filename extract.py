import argparse
import datetime
import logging
import os
import pytesseract
import re

from pathlib import Path
from PIL import Image, ImageFilter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Tuple, Optional

def setup_logging(level: str = 'INFO') -> None:
    """
    Set up a basic logging configuration. Outputs the to both the console and a
    logging file.
    :param level: The logging level to use.
    :return: None
    """

    # Ensure our logging path exists.
    logging_path = Path("logs")
    if not logging_path.exists():
        logging_path.mkdir(parents=True)

    # Configure the logging.
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(logging_path / f"bg-extract-{datetime.date.today().strftime('%d-%B-%Y')}.log"),
            logging.StreamHandler()
        ]
    )


def configure_tesseract_path() -> None:
    """
    Configure tesseract path using an environment variable with a fallback.
    :return: None
    """
    tess_cmd = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    pytesseract.pytesseract.tesseract_cmd = tess_cmd


def clear_output_file(file_path: Path) -> None:
    """
    Open a file and clear its contents.
    :param file_path: The path to the file to clear.
    :return: None
    """
    with file_path.open('w', encoding='utf-8') as f:
        f.write('')
    
    
def crop_and_save(img: Image.Image, crop_box: Tuple[int, int, int, int], out_path: Path) -> None:
    """
    Crop an image and save it to the specified path.
    :param img: The image to crop.
    :param crop_box: The bounding box to crop the image.
    :param out_path: The path to save the cropped image.
    :return: None
    """
    try:
        cropped = img.crop(crop_box)
        cropped.save(out_path)
        logging.info(f"Saved cropped image: {out_path}")
    except Exception as e:
        logging.error(f"Error cropping/saving image {out_path}: {e}")


def ocr(img: Image.Image) -> str:
    """
    Use OCR to extract text from an image.
    :param img: The image to extract text from.
    :return: The text extracted from the image.
    """
    try:
        return pytesseract.image_to_string(img, config='--psm 6')
    except pytesseract.TesseractError as e:
        logging.error(f"OCR failed: {e}")
    except Exception as e:
        logging.error(f"Unexpected OCR error: {e}")
    return ""


def delete_file(file_path: Path) -> None:
    """
    Delete a file from disk.
    :param file_path: The path to the file to delete.
    :return: None
    """
    try:
        file_path.unlink()
        logging.info(f"Deleted file: {file_path}")
    except FileNotFoundError:
        logging.warning(f"File already deleted or not found: {file_path}")
    except PermissionError:
        logging.error(f"Permission denied when deleting {file_path}")
    except Exception as e:
        logging.error(f"Error deleting file {file_path}: {e}")


def format_dialogue(text: str) -> str:
    """
    Format extracted dialogue so it can be copy/pasted into WordPress directly.
    :param text: The extracted dialogue.
    :return: The formatted dialogue.
    """
    lines = text.strip().split('\n')
    formatted_lines = []
    current_speaker = None
    current_dialogue = []
    for line in lines:
        line = line.strip()

        # Look for dialogue options that start with "1:", "2:", etc. Replace
        # the name with Aegon.
        match = re.match(r'^([^a-zA-Z]+):\s*(.+)', line, re.DOTALL)
        if match:
            if current_speaker and current_dialogue:
                formatted_lines.append(f"**{current_speaker}:** *{' '.join(current_dialogue).strip()}*")
                current_dialogue = []
                current_speaker = None

            speaker_num, dialogue = match.groups()
            dialogue = dialogue.replace('\n', ' ').strip()
            formatted_lines.append(f"**Aegon:** *{dialogue}*")
        else:

            # Look for dialogue with a name (e.g. Xzar) and format it ready for
            # WordPress.
            match = re.match(r'^(.*?):\s*(.+)', line)
            if match:
                if current_speaker and current_dialogue:
                    formatted_lines.append(f"**{current_speaker}:** *{' '.join(current_dialogue).strip()}*")
                    current_dialogue = []

                current_speaker, dialogue = match.groups()
                current_dialogue.append(dialogue)
            else:

                # If no name is found, append this line to the previous line's dialogue.
                if line:
                    current_dialogue.append(line)

    # Add the last dialogue
    if current_speaker and current_dialogue:
        formatted_lines.append(f"**{current_speaker}:** *{' '.join(current_dialogue).strip()}*")

    return '\n\n'.join(formatted_lines)



def extract_dialogue_text(img_path: Path, crop_box: Tuple[int, int, int, int], out_folder: Path) -> Optional[str]:
    """
    Extract dialogue text from an image.
    :param img_path: The path to the image to extract text from.
    :param crop_box: The bounding box to crop the image.
    :param out_folder: The path to save the extracted text.
    :return: The text extracted from the image.
    """
    try:
        with Image.open(img_path) as img:

            # Crop the image and convert to black-and white
            cropped = img.crop(crop_box).convert('L')

            # Apply a binary threshold
            threshold = 96
            cropped = cropped.point(lambda p: p > threshold and 255)

            # Reduce contrast. Counter-intuitive but it works better in this
            # instance.
            #enhancer = ImageEnhance.Contrast(cropped)
            #cropped = enhancer.enhance(0.2)

            # Apply a slight blur to minimize background noise
            # cropped = cropped.filter(ImageFilter.GaussianBlur(1))

            # Sharpen the image
            cropped = cropped.filter(ImageFilter.SHARPEN)

            # Output the image for debugging
            output_image_path = out_folder / img_path.name
            cropped.save(output_image_path)

            # Extract the text
            return ocr(cropped)
    except Exception as e:
        logging.error(f"Error processing image {img_path}: {e}")
        return None

def process_dialogue_image_task(idx: int, img_path: Path, crop_box: Tuple[int, int, int, int], out_folder: Path) -> Tuple[int, str, str]:
    """
    Task to process a dialogue image.
    :param idx: The index of the task used to retain the correct order.
    :param img_path: The path to the image to process.
    :param crop_box: The bounding box to crop the image.
    :param out_folder: The path to save the extracted text.
    :return: The text extracted from the image.
    """
    logging.info(f"Processing {img_path.name} ...")
    text = extract_dialogue_text(img_path, crop_box, out_folder)
    if not text or not text.strip():
        logging.warning(f"OCR result is empty or failed for {img_path.name}")
        text = ""
    else:
        text = text.replace("|", "I")
        text = text.replace("{", "I")
        text = text.replace("[", "I")
        text = re.sub(r'(\d);', r'\1:', text)
    return idx, img_path.name, text


def process_dialogue_images(folder: Path, crop_box: Tuple[int, int, int, int], output_file: Path) -> None:
    """
    Extract dialogue from a set of images.
    :param folder: The path to the folder containing the images.
    :param crop_box: The bounding box to crop the image.
    :param output_file: The path to save the extracted text.
    :return: None
    """
    clear_output_file(output_file)

    out_folder = folder / 'out'
    try:
        out_folder.mkdir(exist_ok=True)
    except Exception as e:
        logging.error(f"Could not create output folder '{out_folder}': {e}")
        return

    img_paths = sorted(folder.glob('*.jpg'))
    results = [None] * len(img_paths)  # pre-allocate list for results

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(process_dialogue_image_task, idx, path, crop_box, out_folder) for idx, path in enumerate(img_paths)]

        for future in as_completed(futures):
            idx, name, text = future.result()
            results[idx] = (name, text)

    try:
        with output_file.open('a', encoding='utf-8') as f:
            for name, text in results:
                f.write('\n\n' + '-' * 60 + f'  {name}\n\n')
                f.write(format_dialogue(text))
    except Exception as e:
        logging.error(f"Error writing to output file '{output_file}': {e}")


def process_generic_images(folder: Path, crop_box: Tuple[int, int, int, int]) -> None:
    """
    Crop images based on the given bounding box.
    :param folder: The path to the folder containing the images.
    :param crop_box: The bounding box to crop the image.
    :return: None
    """
    out_folder = folder / 'out'
    out_folder.mkdir(exist_ok=True)

    for img_path in folder.glob('*.jpg'):
        try:
            with Image.open(img_path) as img:
                crop_and_save(img, crop_box, out_folder / img_path.name)
            try:
                img_path.unlink()
            except Exception as e:
                logging.error(f"Error deleting file {img_path}: {e}")
        except Exception as e:
            logging.error(f"Error processing generic image {img_path}: {e}")


def main() -> None:
    """
    Loops through folders and processes images to prepare them for a WordPress
    post.
    :return: None
    """

    # Add some useful command line arguments.
    parser = argparse.ArgumentParser(description="Image dialogue extractor")
    parser.add_argument('--config', default='extract.cfg', help="Path to config file")
    parser.add_argument('--loglevel', default='INFO', help="Logging level")
    args = parser.parse_args()

    # Some basic setup.
    setup_logging(args.loglevel)
    configure_tesseract_path()

    # Get the configuration from a file.
    config_path = Path(args.config)
    if not config_path.exists():
        logging.error(f"Configuration file '{config_path}' not found")
        return

    with config_path.open('r') as config:
        lines = config.readlines()

    # Iterate over the paths in the config.
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            logging.warning(f"Invalid config line (skipping): {line.strip()}")
            continue

        # Extract the folder name and the crop coordinates.
        folder_name = parts[0]
        try:
            crop_coordinates = tuple(map(int, parts[1:5]))
            if len(crop_coordinates) != 4:
                raise ValueError("Crop coordinates must have exactly 4 integers")
        except Exception as e:
            logging.error(f"Invalid crop coordinates in line '{line.strip()}': {e}")
            continue

        # Ensure the folder exists.
        folder_path = Path(folder_name)
        if not folder_path.exists():
            folder_path.mkdir(parents=True)


        # Process each folder one by one.
        if folder_name.lower() == 'dialogue':
            output_file = folder_path / 'dialogue.txt'
            process_dialogue_images(folder_path, crop_coordinates, output_file)
        else:
            process_generic_images(folder_path, crop_coordinates)


if __name__ == "__main__":
    main()
