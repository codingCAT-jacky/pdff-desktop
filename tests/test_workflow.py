import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import ExplicitVRLittleEndian, JPEGBaseline8Bit, UltrasoundImageStorage, UltrasoundMultiFrameImageStorage, generate_uid

from pdff_app.imaging import ImageProblem, decode, inspect_image, model_input
from pdff_app.workflow import exam_folders, export_results, load_qus_csv, predict_exam, scan_exam


def sector_pixels():
    mask = np.zeros((850, 1220), dtype=np.uint8)
    center = (610, 5)
    cv2.ellipse(mask, center, (750, 750), 0, 42, 138, 255, -1)
    cv2.ellipse(mask, center, (230, 230), 0, 42, 138, 0, -1)
    rng = np.random.default_rng(12)
    texture = rng.integers(28, 256, size=mask.shape, dtype=np.uint8)
    return np.where(mask > 0, texture, 0).astype(np.uint8)


def save_raster(path, gray):
    valid, encoded = cv2.imencode(path.suffix.lower(), gray)
    assert valid
    path.write_bytes(encoded.tobytes())


def save_dicom(path, gray, study=None, frames=1, compressed=False):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = JPEGBaseline8Bit if compressed else ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = UltrasoundImageStorage if frames == 1 else UltrasoundMultiFrameImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    dataset = FileDataset(path, {}, file_meta=meta, preamble=b"\x00" * 128)
    dataset.SOPClassUID = meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = study or generate_uid()
    dataset.PatientID = "DEMO"
    dataset.Modality = "US"
    dataset.Rows, dataset.Columns = gray.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    if frames > 1:
        dataset.NumberOfFrames = frames
    if compressed:
        _, jpeg = cv2.imencode(".jpg", gray)
        dataset.PixelData = encapsulate([jpeg.tobytes()] * frames)
        dataset["PixelData"].is_undefined_length = True
    else:
        dataset.PixelData = gray.tobytes() * frames
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


class ConstantPredictor:
    mode, checksum, device = "qus", "checksum-test", "cpu"

    @staticmethod
    def predict(arrays, qus):
        return [qus[0] / 10] * len(arrays)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.exam = self.root / "檢查001"
        self.exam.mkdir()
        self.gray = sector_pixels()

    def test_three_formats_reach_model_input(self):
        png, jpg, dcm = [self.exam / name for name in ("影像.PNG", "影像.jpg", "影像.dcm")]
        save_raster(png, self.gray)
        save_raster(jpg, self.gray)
        save_dicom(dcm, self.gray)
        tensors = [model_input(decode(inspect_image(path))) for path in (png, jpg, dcm)]
        self.assertEqual(tensors[0].shape, (1, 224, 224))
        self.assertEqual(tensors[0].dtype, np.float32)
        np.testing.assert_array_equal(tensors[0], tensors[2])
        self.assertLess(float(abs(tensors[0] - tensors[1]).mean()), 0.03)

    def test_compressed_multiframe_needs_explicit_selection(self):
        dcm = self.exam / "cine.dcm"
        save_dicom(dcm, self.gray, frames=3, compressed=True)
        info = inspect_image(dcm)
        self.assertEqual(info.frames, 3)
        with self.assertRaises(ImageProblem):
            decode(info)
        pending = scan_exam(self.exam, {})
        self.assertTrue(pending.frames[0].needs_frame)
        self.assertEqual(predict_exam(pending, {dcm}, ConstantPredictor(), (0.7, 90)).status, "待確認")
        ready = scan_exam(self.exam, {dcm: 1})
        self.assertFalse(ready.frames[0].problem)
        self.assertEqual(len(ready.frames), 1)
        self.assertEqual(predict_exam(ready, {dcm}, ConstantPredictor(), (0.7, 90)).used, 1)

    def test_mixed_studies_block_whole_exam(self):
        for frame in ("a.dcm", "b.dcm"):
            save_dicom(self.exam / frame, self.gray)
        review = scan_exam(self.exam, {})
        self.assertIn("不同", review.problem)

    def test_single_batch_parity_and_csv(self):
        png = self.exam / "image.png"
        save_raster(png, self.gray)
        (self.exam / "invalid.jpg").write_bytes(b"not a JPEG")
        self.assertEqual(exam_folders(self.exam, False), exam_folders(self.root, True))
        exam = scan_exam(self.exam, {})
        self.assertEqual(len(exam.frames), 2)
        qus = self.root / "qus.csv"
        qus.write_text("exam_id,tai,tsi\n檢查001,0.75,90\n", encoding="utf-8")
        result = predict_exam(exam, {png}, ConstantPredictor(), load_qus_csv(qus)["檢查001"])
        self.assertAlmostEqual(result.pdff_percent, 7.5)
        self.assertEqual(result.used, 1)
        self.assertEqual(predict_exam(exam, {png}, ConstantPredictor(), None).status, "未預測")
        output = self.root / "output.csv"
        export_results(output, [result])
        with output.open(encoding="utf-8-sig", newline="") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["estimated_pdff_percent"], "7.5000")
        self.assertEqual(row["model_sha256"], "checksum-test")
        self.assertEqual(row["images_used"], "1")


if __name__ == "__main__":
    unittest.main()
