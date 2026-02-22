# -*- coding: utf-8 -*-
"""
圖片自動分類系統

本腳本使用 OpenRouter API 實現三階段圖片分類：
1. 提取關鍵字
2. 歸納分類資料夾
3. 將圖片分類移動

功能特色：
- 多執行緒並行處理
- 支援優雅中止 (Ctrl+C)
- 自動處理重複檔名
- 詳細日誌記錄
"""
import os
import shutil
import requests
from PIL import Image
import base64
import json
import time
import io
from typing import List, Dict, Tuple
import concurrent.futures
from tqdm import tqdm
import threading  # 用於實現優雅中止功能
from dotenv import load_dotenv

# 載入 .env 檔案中的環境變數
load_dotenv()

# --- 設定區 ---
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
FOLDER_PATH = os.environ.get("FOLDER_PATH", "")

# --- 進階設定 ---
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"  # OpenRouter API 端點
MODEL = "google/gemini-2.5-flash-lite"  # 使用的 AI 模型名稱
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}  # 支援的圖片格式
MAX_CONCURRENT_REQUESTS = 5  # 最大並行請求數 (根據API限制調整)
MAX_RETRIES = 3  # API請求失敗時的重試次數
DELAY_BETWEEN_RETRIES = 2  # 重試之間的等待時間(秒)
LOG_FILE = "image_classification_log.txt"  # 日誌檔案名稱
MAX_FOLDERS = 40  # 允許建立的最大分類資料夾數量

# --- 提示語 (Prompt) 設定 ---
PROMPT_PHASE_1 = "分析這張圖片，用繁體中文（台灣用語）提供1到3個最相關的描述性關鍵字，並用逗號分隔。例如：'風景, 森林, 步道' 或 '貓, 寵物'。請保持簡潔。"
PROMPT_PHASE_2 = f"""
這裡有一個從大量圖片中提取的關鍵字列表：{{keywords}}
你的任務是：
1. 將這些關鍵字進行語意分組和歸納。
2. 產生一個乾淨、無重複的最終資料夾名稱列表。
3. 總資料夾數量不要超過 {MAX_FOLDERS} 個。
4. 請使用繁體中文（台灣用語）。
5. 最終結果必須是一個 JSON 格式的陣列（list of strings）。
範例輸出：["風景", "寵物", "美食", "人物肖像", "交通工具"]
"""
PROMPT_PHASE_3 = """
分析這張圖片，然後從以下這個預先定義好的資料夾列表中，選擇一個最適合它的分類。
你的回答「只能」是列表中的其中一個名稱，不要包含任何其他文字或解釋。
資料夾列表：
{folder_list}
"""

# --- 全域關閉信號 ---
shutdown_event = threading.Event() # <--- 新增：建立一個全域事件，用於通知所有執行緒停止

def log_message(message: str):
    """記錄日誌訊息到檔案和控制台
    
    Args:
        message (str): 要記錄的訊息內容
    """
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        f.write(log_entry + "\n")
        print(log_entry)

def encode_image_to_base64(image_path: str) -> str:
    """將圖片轉換為 Base64 編碼字串 (JPEG格式, 85%品質)
    
    Args:
        image_path (str): 圖片檔案路徑
        
    Returns:
        str: Base64編碼的字串，失敗時返回None
    """
    try:
        with Image.open(image_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
    except Exception as e:
        log_message(f"警告：圖片編碼失敗 {os.path.basename(image_path)}: {e}")
        return None

def call_llm_api(prompt: str, image_base64: str = None) -> Dict:
    """呼叫 OpenRouter API 進行圖片/文字分析
    
    Args:
        prompt (str): 給模型的提示語
        image_base64 (str, optional): 圖片的Base64編碼字串
        
    Returns:
        Dict: API回應的JSON資料
        
    Raises:
        RequestException: 當所有重試失敗時拋出
    """
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    content = [{"type": "text", "text": prompt}]
    if image_base64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
        })
        
    data = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1024
    }

    for attempt in range(MAX_RETRIES):
        if shutdown_event.is_set(): # <--- 新增：在每次嘗試請求前檢查關閉信號
            raise InterruptedError("程式已中止")

        try:
            response = requests.post(OPENROUTER_URL, headers=headers, json=data, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            log_message(f"API 請求錯誤 (第 {attempt + 1} 次嘗試): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(DELAY_BETWEEN_RETRIES * (attempt + 1))
            else:
                raise
    
def worker_task(func, *args):
    """工作任務包裝器，用於檢查中止信號和錯誤處理
    
    Args:
        func: 要執行的函式
        *args: 函式參數
        
    Returns:
        各階段函式的預設返回值當中止時，否則返回函式執行結果
    """
    if shutdown_event.is_set():
        # 如果在任務開始前就收到信號，直接返回預設值
        if func.__name__ == "phase_1_get_keywords_for_image":
            return args[0], []
        if func.__name__ == "phase_3_classify_image":
            return args[0], "未分類"
        return None
    try:
        return func(*args)
    except InterruptedError: # <--- 新增：捕捉到我們自己拋出的中斷錯誤
        # 安靜地處理，返回預設值，避免顯示錯誤訊息
        if func.__name__ == "phase_1_get_keywords_for_image":
            return args[0], []
        if func.__name__ == "phase_3_classify_image":
            return args[0], "未分類"
        return None

# 【階段一、二、三的函式...保持不變】
# (這裡省略了 phase_1_get_keywords_for_image, phase_2_summarize_keywords, 
#  phase_3_classify_image, move_file 的程式碼，因為它們除了被 worker_task 呼叫外，內部邏輯不變)
def phase_1_get_keywords_for_image(image_path: str) -> Tuple[str, List[str]]:
    image_base64 = encode_image_to_base64(image_path)
    if not image_base64:
        return image_path, []
    try:
        result = call_llm_api(PROMPT_PHASE_1, image_base64)
        keywords_str = result['choices'][0]['message']['content'].strip()
        keywords = [k.strip() for k in keywords_str.replace('，', ',').split(',') if k.strip()]
        return image_path, keywords
    except Exception as e:
        if not isinstance(e, InterruptedError):
            log_message(f"階段一錯誤 (分析 {os.path.basename(image_path)}): {e}")
        return image_path, []

def phase_2_summarize_keywords(all_keywords: List[str]) -> List[str]:
    log_message("--- 進入階段二：歸納關鍵字以產生資料夾列表 ---")
    if not all_keywords:
        log_message("警告：沒有從任何圖片中提取到關鍵字。無法進行歸納。")
        return []
    keyword_str_for_prompt = ", ".join(list(set(all_keywords)))
    prompt = PROMPT_PHASE_2.format(keywords=keyword_str_for_prompt)
    try:
        result = call_llm_api(prompt)
        content = result['choices'][0]['message']['content']
        json_str = content[content.find('['):content.rfind(']')+1]
        folder_list = json.loads(json_str)
        log_message(f"成功歸納出 {len(folder_list)} 個資料夾：{', '.join(folder_list)}")
        return folder_list
    except Exception as e:
        log_message(f"階段二錯誤 (歸納關鍵字): {e}")
        from collections import Counter
        return [item for item, count in Counter(all_keywords).most_common(MAX_FOLDERS)]

def phase_3_classify_image(image_path: str, folder_list_str: str) -> Tuple[str, str]:
    image_base64 = encode_image_to_base64(image_path)
    if not image_base64:
        return image_path, "未分類"
    prompt = PROMPT_PHASE_3.format(folder_list=folder_list_str)
    try:
        result = call_llm_api(prompt, image_base64)
        category = result['choices'][0]['message']['content'].strip().strip('`"')
        if category in folder_list_str:
            return image_path, category
        else:
            log_message(f"警告：AI 回傳了不在列表中的分類 '{category}'，將其歸為 '未分類'")
            return image_path, "未分類"
    except Exception as e:
        if not isinstance(e, InterruptedError):
            log_message(f"階段三錯誤 (分類 {os.path.basename(image_path)}): {e}")
        return image_path, "未分類"

def move_file(src_path: str, category: str):
    if category == "未分類" and src_path.startswith(os.path.join(FOLDER_PATH, "未分類")):
        return
    dest_folder = os.path.join(FOLDER_PATH, category)
    os.makedirs(dest_folder, exist_ok=True)
    dest_path = os.path.join(dest_folder, os.path.basename(src_path))
    if os.path.exists(dest_path):
        base, ext = os.path.splitext(os.path.basename(src_path))
        i = 1
        while os.path.exists(dest_path):
            dest_path = os.path.join(dest_folder, f"{base}_{i}{ext}")
            i += 1
    shutil.move(src_path, dest_path)

def main():
    """主執行流程，包含三階段處理：
    1. 提取關鍵字
    2. 歸納分類
    3. 移動檔案
    """
    log_message("=== 開始執行圖片分類腳本 (按下 Ctrl+C 可隨時中止) ===")
    
    # ... (前置檢查保持不變) ...
    if not API_KEY:
        log_message("錯誤：未設定 OPENROUTER_API_KEY，請在 .env 檔案中填入你的 OpenRouter API 金鑰。")
        return
    if not FOLDER_PATH:
        log_message("錯誤：未設定 FOLDER_PATH，請在 .env 檔案中填入圖片資料夾路徑。")
        return
    if not os.path.isdir(FOLDER_PATH):
        log_message(f"錯誤：指定的資料夾不存在 -> {FOLDER_PATH}")
        return
    image_paths = [os.path.join(FOLDER_PATH, f) for f in os.listdir(FOLDER_PATH) 
                   if os.path.isfile(os.path.join(FOLDER_PATH, f)) and f.lower().endswith(tuple(IMAGE_EXTENSIONS))]
    if not image_paths:
        log_message("在指定資料夾中未找到任何支援格式的圖片。")
        return
    log_message(f"找到 {len(image_paths)} 張圖片，準備開始處理。")


    # --- 階段一：並行分析所有圖片，提取關鍵字 ---
    log_message(f"--- 進入階段一：分析 {len(image_paths)} 張圖片以提取關鍵字 (並行數: {MAX_CONCURRENT_REQUESTS}) ---")
    all_keywords = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as executor:
        future_to_path = {executor.submit(worker_task, phase_1_get_keywords_for_image, path): path for path in image_paths}
        for future in tqdm(concurrent.futures.as_completed(future_to_path), total=len(image_paths), desc="分析圖片中"):
            if shutdown_event.is_set(): break # <--- 新增：如果已中止，跳出迴圈
            path, keywords = future.result()
            if keywords:
                all_keywords.extend(keywords)

    if shutdown_event.is_set(): return # <--- 新增：如果已中止，直接結束 main 函式

    # --- 階段二：彙總關鍵字，產生最終資料夾列表 ---
    final_folders = phase_2_summarize_keywords(all_keywords)
    if not final_folders:
        log_message("錯誤：無法產生最終資料夾列表，程式中止。")
        return

    # --- 階段三：並行分類所有圖片並移動 ---
    log_message(f"--- 進入階段三：將 {len(image_paths)} 張圖片分類至 {len(final_folders)} 個資料夾中 ---")
    folder_list_str = "\n- ".join(final_folders)
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as executor:
        future_to_classify = {executor.submit(worker_task, phase_3_classify_image, path, folder_list_str): path for path in image_paths}
        for future in tqdm(concurrent.futures.as_completed(future_to_classify), total=len(image_paths), desc="分類並移動檔案"):
            if shutdown_event.is_set(): break # <--- 新增：如果已中止，跳出迴圈
            path, category = future.result()
            move_file(path, category)
    
    log_message("=== 分類任務完成！ ===")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt: # <--- 修改：捕捉到 Ctrl+C
        log_message("\n偵測到使用者中斷 (Ctrl+C)，正在優雅地停止...")
        shutdown_event.set() # <--- 新增：設定關閉信號
    except Exception as e:
        log_message(f"發生未預期的嚴重錯誤: {e}")
    finally:
        if shutdown_event.is_set():
            log_message("程式已安全中止。部分檔案可能未被處理。")