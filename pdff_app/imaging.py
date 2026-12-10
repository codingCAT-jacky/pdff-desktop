from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.misc import is_dicom
from pydicom.pixels import pixel_array

from .sector_crop import crop_image


RASTER_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DICOM_EXTENSIONS = {".dcm", ".dicom"}
MAX_PIXELS = 20_000_000


class ImageProblem(ValueError):
    pass


@dataclass(frozen=True)
class ImageInfo:
    path: Path
    is_dicom: bool
    frames: int = 1
    patient_id: str = ""
    study_uid: str = ""
    transfer_syntax: str = ""
    photometric: str = ""


def inspect_image(path: Path) -> ImageInfo | None:
    if path.suffix.lower() in RASTER_EXTENSIONS:
        return ImageInfo(path, False)
    if path.suffix.lower() not in DICOM_EXTENSIONS and not is_dicom(path):
        return None
    try:
        metadata = pydicom.dcmread(path, stop_before_pixels=True)
        if metadata.get("Modality") != "US":
            raise ImageProblem("DICOM 並非超音波影像。")
        rows, columns = int(metadata.Rows), int(metadata.Columns)
        frames = int(metadata.get("NumberOfFrames", 1))
        if rows <= 0 or columns <= 0 or rows * columns > MAX_PIXELS or frames <= 0:
            raise ImageProblem("DICOM 影像尺寸或幀數不受支援。")
        return ImageInfo(
            path, True, frames, str(metadata.get("PatientID", "")),
            str(metadata.get("StudyInstanceUID", "")),
            str(metadata.file_meta.get("TransferSyntaxUID", "")),
            str(metadata.get("PhotometricInterpretation", "")),
        )
    except ImageProblem:
        raise
    except (pydicom.errors.InvalidDicomError, OSError, AttributeError, TypeError, ValueError):
        raise ImageProblem("無法讀取 DICOM 影像資訊。") from None


def decode(info: ImageInfo, frame: int | None = None) -> np.ndarray:
    if not info.is_dicom:
        try:
            image = cv2.imdecode(np.fromfile(info.path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            image = None
        if image is None:
            raise ImageProblem("無法解碼 PNG 或 JPG。")
        if image.shape[0] * image.shape[1] > MAX_PIXELS:
            raise ImageProblem("影像尺寸超出支援範圍。")
        return image

    if info.frames > 1 and frame is None:
        raise ImageProblem("請先選擇 DICOM 的 B-mode 代表幀。")
    if frame is not None and not 0 <= frame < info.frames:
        raise ImageProblem("所選 DICOM 幀不在範圍內。")
    if info.photometric not in {"RGB", "YBR_FULL", "YBR_FULL_422", "MONOCHROME1", "MONOCHROME2"}:
        raise ImageProblem("此 DICOM 的色彩格式尚未支援。")
    try:
        pixels = pixel_array(info.path, index=frame)
    except (OSError, RuntimeError, NotImplementedError, ValueError, AttributeError, TypeError):
        raise ImageProblem(f"無法解碼 DICOM 像素（Transfer Syntax {info.transfer_syntax or '未知'}）。") from None

    # Match the research DICOM export's min–max conversion before sector cropping.
    scaled = cv2.normalize(pixels, None, 0, 255, cv2.NORM_MINMAX)
    as_bytes = np.clip(scaled, 0, 255).astype(np.uint8)
    if as_bytes.ndim == 2:
        if info.photometric == "MONOCHROME1":
            as_bytes = cv2.bitwise_not(as_bytes)
        return cv2.cvtColor(as_bytes, cv2.COLOR_GRAY2BGR)
    if as_bytes.ndim == 3 and as_bytes.shape[-1] == 3:
        return cv2.cvtColor(as_bytes, cv2.COLOR_RGB2BGR)
    raise ImageProblem("選取的 DICOM 影像不是可用的單幀格式。")


def model_input(image: np.ndarray) -> np.ndarray:
    try:
        sector, _, damaged = crop_image(image)
    except (ValueError, TypeError, IndexError, OverflowError, np.linalg.LinAlgError, cv2.error):
        raise ImageProblem("找不到符合研究前處理的 B-mode 掃描區。") from None
    if damaged or not len(sector):
        raise ImageProblem("B-mode 掃描區太小或不完整。")

    hsv = cv2.cvtColor(sector, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (20, 100, 100), (40, 255, 255))
    if np.any(yellow):
        dilation = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        yellow = cv2.dilate(yellow, dilation, iterations=2)
        sector = cv2.inpaint(sector, yellow, 2, cv2.INPAINT_TELEA)
    return tensor_from_sector(sector)


def tensor_from_sector(sector: np.ndarray) -> np.ndarray:
    height, width = sector.shape[:2]
    y, x = height // 2, width // 2
    gray = sector[max(y - 270, 0):y + 270, max(x - 270, 0):x + 270, 0]
    gray = gray.astype(np.float32) / 255.0
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized[None, ...])


def thumbnail(image: np.ndarray) -> bytes:
    height, width = image.shape[:2]
    scale = min(1.0, 440 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return encoded.tobytes()
