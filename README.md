# 肝臟 PDFF 估計桌面程式

Windows 院內研究試用版。使用 ConvNeXt 對一次超音波檢查估計 PDFF。原始影像和數值均由本機讀取，結果由操作人員選擇是否匯出。

## 設定與啟動

需要 Windows 10／11 x64 和 Python 3.12。第一次設定時在 PowerShell 執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

將研究專案的兩個**未分割**模型權重複製到 models 資料夾。B-mode 使用 convBase-NS.pth，B-mode＋TAI＋TSI 使用 conv2QUS-NS.pth。權重以本機檔案方式交付，Git 忽略權重、影像及結果 CSV。兩個權重各自對應一個模式，也可在「設定」指定另一個模型資料夾。

設定完成後，雙擊 **launch.cmd** 開啟介面。也可以在 PowerShell 執行 **.\.venv\Scripts\python.exe -m pdff_app**。預設在 CPU 上推論。使用已安裝 CUDA 版 PyTorch 的環境時，可透過 **launch.cmd --device cuda** 選擇 GPU。

## 打包 Windows 執行檔

在上面建立的 CPU 環境安裝 PyInstaller 6，然後執行 **.\package_windows.ps1**。交付時保留 dist 內 PDFF-Desktop 的完整目錄，並在執行檔旁的 models 資料夾放入兩個權重。打包結果不納入 Git。

## 使用方式

1. 預設「單一檢查」。選擇包含一次超音波檢查的資料夾，選擇 B-mode 或 B-mode＋TAI＋TSI，並輸入同次檢查的平均 QUS 值。
2. 批次處理時勾選「批次模式」，選擇直接包含各檢查子資料夾的上層資料夾。多模態批次另匯入 UTF-8 CSV，欄位為 exam_id,tai,tsi。exam_id 為子資料夾名稱，區分大小寫。
3. 按「檢查影像」，展開檢查列並點選檔案，即可對照原圖與模型實際採用的影像。可取消勾選不適合的影像。若匯入多幀 DICOM，對該檔選擇一個代表幀，或取消勾選。
4. 按「開始預測」。結果每次檢查一列。可匯出 CSV，包含採用張數、狀態、估計 PDFF、模型 SHA-256、前處理版本和此次執行所用裝置。

## 影像與資料規則

- 資料夾直接放入未裁切 B-mode PNG、JPG／JPEG 或超音波 DICOM。批次模式只掃描第一層子資料夾，各檢查只讀其直屬檔案。PNG 和 JPG 依資料夾分組。含多個 PatientID 或 StudyInstanceUID 的 DICOM 資料夾會被拒絕。
- DICOM 支援單幀及人工選取代表幀，採用已安裝的解碼器處理壓縮像素。能否推論仍取決於掃描區能否用現有研究前處理成功定位。匯出配置、機型、雙畫面、彩色影像和亮度轉換應用院方樣本確認。
- 現有前處理為定位扇形掃描區、處理黃色標記、中央 540×540 裁切、取原訓練通道與縮放至 224×224。每張可用影像各自預測後，等權平均成檢查 PDFF。此工具顯示的是模型估計值。
- 使用提供研究資料的量測流程、尺度和順序輸入 TAI、TSI，兩項都要填。缺 QUS 的檢查可以明確改選 B-mode 後重跑。
- 以院內研究試用為目的。模型版本、輸入支援範圍和臨床用途應以實際驗證及院方審查為準。

## 測試

**.\.venv\Scripts\python.exe -m unittest discover -s tests -v**

測試素材由程式產生。程式碼、依賴清單和測試可以獨立使用，實際推論時請安裝對應權重。
