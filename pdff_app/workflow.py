import csv
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from . import APP_VERSION, PREPROCESS_VERSION
from .imaging import ImageInfo, ImageProblem, decode, inspect_image, model_input, thumbnail


@dataclass(frozen=True)
class FrameReview:
    path: Path
    info: ImageInfo | None = None
    frame: int | None = None
    fingerprint: tuple[int, int] | None = None
    original_preview: bytes = b""
    model_preview: bytes = b""
    problem: str = ""

    @property
    def needs_frame(self) -> bool:
        return self.info is not None and self.info.frames > 1 and self.frame is None


@dataclass(frozen=True)
class ExamReview:
    folder: Path
    frames: tuple[FrameReview, ...]
    problem: str = ""

    @property
    def exam_id(self) -> str:
        return self.folder.name


@dataclass(frozen=True)
class Result:
    exam_id: str
    model: str
    pdff_percent: float | None
    used: int
    found: int
    status: str
    message: str = ""
    model_sha256: str = ""
    device: str = ""


def read_qus(tai: str, tsi: str) -> tuple[float, float]:
    try:
        values = float(tai), float(tsi)
    except ValueError:
        raise ValueError("請填寫同一次檢查的 TAI 與 TSI 數值。") from None
    if not all(isfinite(x) and x > 0 and x <= np.finfo(np.float32).max for x in values):
        raise ValueError("TAI 與 TSI 必須是有效的正數。")
    return values


def load_qus_csv(path: Path) -> dict[str, tuple[float, float] | str]:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"exam_id", "tai", "tsi"} <= set(reader.fieldnames):
            raise ValueError("QUS CSV 必須含有 exam_id、tai、tsi 三個欄位。")
        for row in reader:
            exam_id = (row["exam_id"] or "").strip()
            if not exam_id:
                raise ValueError(f"QUS CSV 第 {reader.line_num} 列缺少 exam_id。")
            if exam_id in rows:
                raise ValueError(f"QUS CSV 第 {reader.line_num} 列的 exam_id 重複。")
            try:
                rows[exam_id] = read_qus(row["tai"] or "", row["tsi"] or "")
            except ValueError as error:
                rows[exam_id] = str(error)
    return rows


def exam_folders(folder: Path, batch: bool) -> list[Path]:
    if not folder.is_dir():
        raise ValueError("請選擇可讀取的資料夾。")
    if not batch:
        return [folder]
    folders = sorted(
        (path for path in folder.iterdir() if path.is_dir() and not path.is_symlink() and not path.is_junction()),
        key=lambda path: path.name.casefold(),
    )
    if not folders:
        raise ValueError("批次資料夾下沒有檢查子資料夾。")
    return folders


def file_version(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def scan_exam(
    folder: Path,
    selected_frames: dict[Path, int],
    cancelled: Callable[[], bool] = lambda: False,
) -> ExamReview:
    items = []
    patients = set()
    studies = set()
    try:
        paths = sorted(folder.iterdir(), key=lambda path: path.name.casefold())
    except OSError:
        return ExamReview(folder, (), "無法讀取檢查資料夾。")

    for file in paths:
        if cancelled():
            raise InterruptedError
        if not file.is_file() or file.is_symlink():
            continue
        info = frame = version = None
        original = b""
        try:
            version = file_version(file)
            info = inspect_image(file)
            if info is None:
                continue
            if info.patient_id:
                patients.add(info.patient_id)
            if info.study_uid:
                studies.add(info.study_uid)
            frame = selected_frames.get(file)
            image = decode(info, frame)
            original = thumbnail(image)
            array = model_input(image)
            preview = thumbnail(np.rint(array[0] * 255).astype(np.uint8))
            if file_version(file) != version:
                raise ImageProblem("檔案在檢查期間被修改，請重新檢查。")
            items.append(FrameReview(file, info, frame, version, original, preview))
        except (ImageProblem, OSError) as error:
            problem = str(error) if isinstance(error, ImageProblem) else "無法讀取檔案。"
            items.append(FrameReview(file, info, frame, version, original, problem=problem))

    problem = ""
    if len(patients) > 1 or len(studies) > 1:
        problem = "此資料夾含不同病人或不同 Study 的 DICOM，請分開匯入。"
    elif not items:
        problem = "找不到 PNG、JPG 或 DICOM 影像。"
    return ExamReview(folder, tuple(items), problem)


def predict_exam(
    exam: ExamReview,
    included: set[Path],
    predictor,
    qus: tuple[float, float] | str | None,
    cancelled: Callable[[], bool] = lambda: False,
    batch_size: int = 8,
) -> Result:
    def result(status, message="", prediction=None, used=0):
        return Result(
            exam.exam_id, predictor.mode, prediction, used, len(exam.frames),
            status, message, predictor.checksum, str(predictor.device),
        )

    if exam.problem:
        return result("未預測", exam.problem)
    if predictor.mode == "qus" and not isinstance(qus, tuple):
        return result("未預測", qus or "找不到同次檢查的 TAI 與 TSI。")
    images = [item for item in exam.frames if item.path in included]
    if any(item.needs_frame for item in images):
        return result("待確認", "請先選擇 DICOM 代表幀，或在清單取消勾選該檔。")
    if not images or any(item.problem for item in images):
        return result("未預測", "沒有可用的 B-mode 影像。")

    predictions = []
    try:
        for start in range(0, len(images), batch_size):
            if cancelled():
                raise InterruptedError
            arrays = []
            for image in images[start:start + batch_size]:
                if file_version(image.path) != image.fingerprint:
                    raise ImageProblem("檔案在檢查後被修改，請重新檢查。")
                arrays.append(model_input(decode(image.info, image.frame)))
                if file_version(image.path) != image.fingerprint:
                    raise ImageProblem("檔案在推論期間被修改，請重新檢查。")
            predictions.extend(predictor.predict(arrays, qus))
    except (ImageProblem, OSError, RuntimeError, ValueError) as error:
        message = str(error) if isinstance(error, ImageProblem) else "推論失敗，請檢查影像或模型設定。"
        return result("未預測", message)
    percent = 100 * fsum(predictions) / len(predictions)
    if not 0 <= percent <= 100:
        return result("待確認", "模型輸出超出 0–100%，請檢查輸入。")
    skipped = len(exam.frames) - len(predictions)
    message = f"採用 {len(predictions)} 張，未採用 {skipped} 個檔案。" if skipped else ""
    return result("完成", message, percent, len(predictions))


def _csv_text(value: str) -> str:
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def export_results(path: Path, results: list[Result]):
    exported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "exam_id", "model", "estimated_pdff_percent", "images_used", "files_found",
            "status", "message", "app_version", "preprocess_version", "model_sha256", "device", "exported_at_utc",
        ])
        for row in results:
            pdff = "" if row.pdff_percent is None else f"{row.pdff_percent:.4f}"
            writer.writerow([
                _csv_text(row.exam_id), row.model, pdff, row.used, row.found, row.status,
                _csv_text(row.message), APP_VERSION, PREPROCESS_VERSION, row.model_sha256, row.device, exported_at,
            ])
