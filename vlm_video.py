from IPython.display import Image, display

import base64
import cv2


def _encode_frame(frame):
    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        raise ValueError("Failed to encode frame as JPEG.")
    return base64.b64encode(buffer).decode("utf-8")


def extract_frame_list(frames):
    base64_frames = [_encode_frame(frame) for frame in frames]
    print(len(base64_frames), "frames encoded.")
    return base64_frames


def extract_frames(video_path, preview=False):
    video = cv2.VideoCapture(video_path)

    base64_frames = []
    while video.isOpened():
        success, frame = video.read()
        if not success:
            break
        base64_frames.append(_encode_frame(frame))

    video.release()
    print(len(base64_frames), "frames read.")

    if preview and base64_frames:
        display_handle = display(None, display_id=True)
        for img in base64_frames:
            display_handle.update(Image(data=base64.b64decode(img.encode("utf-8"))))

    return base64_frames
