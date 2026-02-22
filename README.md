# 圖片自動分類系統

使用 AI 自動分析圖片內容，並透過三階段流程將圖片智慧分類至對應資料夾。
底層呼叫 [OpenRouter](https://openrouter.ai/) API，模型預設為 `google/gemini-2.5-flash-lite`。

---

## 功能特色

- **三階段 AI 分類流程**：提取關鍵字 → 歸納資料夾 → 自動移動歸檔
- **多執行緒並行處理**：同時送出多個 API 請求，大幅縮短處理時間
- **優雅中止**：隨時按下 `Ctrl+C` 可安全停止，已處理的檔案不受影響
- **自動處理重複檔名**：目標路徑若有同名檔案，自動加上編號後綴
- **詳細日誌紀錄**：每次執行結果寫入 `image_classification_log.txt`
- **支援格式**：`.jpg` / `.jpeg` / `.png` / `.gif` / `.bmp` / `.webp`

---

## 運作原理

```
┌─────────────────────────────────────────────────────────┐
│  階段一：關鍵字提取（並行）                              │
│  對每張圖片呼叫 Vision API，取得 1~3 個繁體中文關鍵字    │
└───────────────────────┬─────────────────────────────────┘
                        │ 彙整所有關鍵字
┌───────────────────────▼─────────────────────────────────┐
│  階段二：歸納資料夾（單次）                              │
│  將全部關鍵字送給 AI 歸納，產生不超過 40 個資料夾名稱    │
└───────────────────────┬─────────────────────────────────┘
                        │ 最終資料夾清單
┌───────────────────────▼─────────────────────────────────┐
│  階段三：圖片分類與移動（並行）                          │
│  對每張圖片再次呼叫 Vision API，從清單中選出最佳分類     │
│  並將圖片移動至對應的子資料夾                            │
└─────────────────────────────────────────────────────────┘
```

---

## 環境需求

- Python 3.8 以上
- 有效的 [OpenRouter API 金鑰](https://openrouter.ai/keys)
- 網路連線

---

## 安裝步驟

### 1. 安裝相依套件

```bash
pip install requests Pillow tqdm python-dotenv
```

### 2. 設定環境變數

複製範本檔並填入你自己的設定：

```bash
cp .env.example .env
```

編輯 `.env`：

```env
# OpenRouter API 金鑰（從 https://openrouter.ai/keys 取得）
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxx

# 欲分類的圖片資料夾完整路徑
FOLDER_PATH=D:\MyImages
```

> **注意：** `.env` 已列入 `.gitignore`，不會被提交至版本控制。請勿將金鑰直接寫進程式碼。

### 3. 執行腳本

```bash
python classify_images.py
```

---

## 進階設定

以下參數可直接在 `classify_images.py` 中調整：

| 變數 | 預設值 | 說明 |
|------|--------|------|
| `MODEL` | `google/gemini-2.5-flash-lite` | 使用的 AI 模型（可換成任何 OpenRouter 支援的 Vision 模型） |
| `MAX_CONCURRENT_REQUESTS` | `5` | 同時送出的最大 API 請求數，依 API 速率限制調整 |
| `MAX_RETRIES` | `3` | 單次 API 請求失敗時的最大重試次數 |
| `DELAY_BETWEEN_RETRIES` | `2` | 重試之間的等待秒數（每次重試遞增） |
| `MAX_FOLDERS` | `40` | AI 歸納出的最大資料夾數量上限 |
| `LOG_FILE` | `image_classification_log.txt` | 日誌輸出檔名 |

---

## 專案結構

```
classify_image/
├── classify_images.py          # 主程式
├── .env                        # 金鑰與路徑設定（本機使用，不提交）
├── .env.example                # 設定範本（可提交）
├── .gitignore                  # 版本控制排除清單
├── image_classification_log.txt  # 執行日誌（自動產生）
└── README.md
```

---

## 注意事項

1. **先用少量圖片測試**：建議先用 10~20 張測試，確認分類結果符合預期再大批處理。
2. **API 費用**：每張圖片會呼叫 Vision API 兩次（階段一與階段三），請留意 OpenRouter 的使用額度。
3. **模型替換**：若需要更高精確度，可將 `MODEL` 改為如 `google/gemini-2.5-pro` 等較強的模型。
4. **中止後重跑**：`Ctrl+C` 中止後，已移動的圖片不會退回原位；重新執行時只會處理仍在根目錄的圖片。
5. **日誌查看**：執行過程中若遇到錯誤，可查閱 `image_classification_log.txt` 取得詳細訊息。
