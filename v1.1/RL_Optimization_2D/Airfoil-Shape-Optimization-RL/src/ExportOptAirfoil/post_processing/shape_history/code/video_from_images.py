from pathlib import Path
import re
import sys

print("Starting video_from_images.py...", flush=True)
print("Importing OpenCV...", flush=True)
import cv2
print("OpenCV imported.", flush=True)


# Change this value to control the video speed.
fps = 50



CODE_DIR = Path(__file__).resolve().parent
SHAPE_HISTORY_DIR = CODE_DIR.parent
IMAGES_DIR = SHAPE_HISTORY_DIR / "images"
OUTPUT_VIDEO_STEM = SHAPE_HISTORY_DIR / "shape_history_video"
IMAGE_PATTERN = re.compile(r"^iteration_(\d+)\.png$")
VIDEO_WRITER_OPTIONS = [
    ("MJPG", ".avi"),
    ("XVID", ".avi"),
]


def iteration_number(image_path):
    match = IMAGE_PATTERN.match(image_path.name)
    if match is None:
        return None
    return int(match.group(1))


def get_ordered_images():
    print(f"Looking for images in: {IMAGES_DIR}", flush=True)

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")

    numbered_images = []
    for image_path in IMAGES_DIR.glob("iteration_*.png"):
        number = iteration_number(image_path)
        if number is not None:
            numbered_images.append((number, image_path))

    if not numbered_images:
        raise FileNotFoundError(
            f"No images found matching 'iteration_0001.png', 'iteration_0002.png', ... in {IMAGES_DIR}"
        )

    numbered_images.sort(key=lambda item: item[0])
    print(f"Found {len(numbered_images)} images.", flush=True)
    return [image_path for _, image_path in numbered_images]


def create_video_writer(width, height):
    for codec, extension in VIDEO_WRITER_OPTIONS:
        output_video = OUTPUT_VIDEO_STEM.with_suffix(extension)
        print(f"Trying video writer: {codec} -> {output_video}", flush=True)

        video_writer = cv2.VideoWriter(
            str(output_video),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )

        if video_writer.isOpened():
            print(f"Using video writer: {codec}", flush=True)
            return video_writer, output_video

        video_writer.release()

    raise RuntimeError("Could not create a video file with any available codec.")


def build_video(image_paths):
    print(f"Reading first image: {image_paths[0].name}", flush=True)
    first_frame = cv2.imread(str(image_paths[0]))
    if first_frame is None:
        raise ValueError(f"Could not read image: {image_paths[0]}")

    height, width, _ = first_frame.shape
    print(f"Frame size: {width}x{height}", flush=True)
    video_writer, output_video = create_video_writer(width, height)

    print("Video writer opened. Processing frames...", flush=True)

    try:
        total_frames = len(image_paths)
        for index, image_path in enumerate(image_paths, start=1):
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise ValueError(f"Could not read image: {image_path}")

            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))

            video_writer.write(frame)

            if index == 1 or index == total_frames or index % 25 == 0:
                print(f"Processed {index}/{total_frames}: {image_path.name}", flush=True)
    finally:
        video_writer.release()

    return output_video


def main():
    if fps <= 0:
        raise ValueError("fps must be greater than 0")

    image_paths = get_ordered_images()
    output_video = build_video(image_paths)
    print(f"Created video: {output_video}")
    print(f"Frames used: {len(image_paths)}")
    print(f"FPS: {fps}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
