import os
import re
import ssl
import json
import time
import queue
import inspect
import threading
import traceback
import faulthandler
from contextlib import nullcontext
from collections import deque
from difflib import SequenceMatcher

faulthandler.enable()
ssl._create_default_https_context = ssl._create_unverified_context

# Важно: RUAccent (onnxruntime) импортируем ДО torch, чтобы избежать конфликта DLL
from ruaccent import RUAccent
import cv2
import numpy as np
import soundfile as sf
import torch
import torchaudio
import easyocr
import sounddevice as sd
from huggingface_hub import hf_hub_download
from f5_tts.api import F5TTS
from f5_tts.infer.utils_infer import (
    preprocess_ref_audio_text,
    infer_batch_process,
    chunk_text,
)

# Ускорение матричных операций на Tensor Cores (Ampere+)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# --- НАСТРОЙКИ ---
DEVICE_INDEX = 0
AUDIO_DEVICE = 4
CAPTURE_WIDTH = 1920
CAPTURE_HEIGHT = 1080
ROI_FILE = "roi.json"

REF_FILE = r"C:\gta_dub\voices\male.wav"
REF_TEXT = "Текстовая фраза, озвученная в семпле"
REF_PAD_SEC = 0.30       # Короткая пауза в конце референса

F5_NFE_STEP = 14          # Базовое число шагов (для очень коротких фраз поднимется до 10)
F5_SHORT_NFE_STEP = 16   # Для фраз короче 25 символов
F5_BASE_SPEED = 1.25     # Обычный темп речи
F5_CATCHUP_SPEED = 1.38  # Ускорение, если в очереди накопилось 2+ реплики
MAX_QUEUE_SIZE = 6

SCAN_INTERVAL = 0.04
DEBOUNCE_INTERVAL = 0.07    # Даём 2-й строке успеть полностью отрисоваться
DIFF_PIXELS_THRESHOLD = 250 # Вместо mean < 1.5 (~1630 пикс.)
SIMILARITY_THRESHOLD = 0.80

gpu_lock = threading.Lock()


class FrameGrabber:
    """Читает кадры с карты захвата в фоне, всегда держа в памяти самый свежий."""
    def __init__(self, device_index: int, width: int, height: int):
        print(f"[CAPTURE] Подключение к карте захвата (индекс {device_index})...")
        self.cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"Не удалось открыть карту захвата (индекс {device_index}).")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

        for _ in range(50):
            if self.latest_frame is not None:
                h, w = self.latest_frame.shape[:2]
                print(f"[CAPTURE] Сигнал получен: {w}x{h}")
                return
            time.sleep(0.05)
        raise RuntimeError("Карта захвата не отдаёт кадры. Проверьте HDMI.")

    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.latest_frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def get_roi(grabber: FrameGrabber) -> dict:
    if os.path.exists(ROI_FILE):
        with open(ROI_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    input("\nНажмите ENTER, когда на экране видны субтитры...")
    frame = grabber.get_frame()
    h, w = frame.shape[:2]
    scale = 1.0 if w <= 1600 else 1600 / w
    preview = cv2.resize(frame, (int(w * scale), int(h * scale)))

    r = cv2.selectROI("Select Subtitles Area (Press ENTER)", preview, showCrosshair=True)
    cv2.destroyAllWindows()

    roi = {
        "x1": int(r[0] / scale),
        "y1": int(r[1] / scale),
        "x2": int((r[0] + r[2]) / scale),
        "y2": int((r[1] + r[3]) / scale),
    }
    with open(ROI_FILE, "w", encoding="utf-8") as f:
        json.dump(roi, f, indent=2)
    return roi


def preprocess_image(bgr_crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 195, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_not(thresh)


def crop_to_text(binary_img: np.ndarray, pad: int = 12) -> np.ndarray | None:
    """Обрезает бинарное изображение по границам чёрных пикселей для ускорения EasyOCR."""
    ys, xs = np.where(binary_img < 128)
    if len(ys) < 25:
        return None
    h, w = binary_img.shape[:2]
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + pad + 1)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    return binary_img[y1:y2, x1:x2]


def is_similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= SIMILARITY_THRESHOLD

def extract_new_tail(new_phrase: str, history: deque) -> str:
    """
    Отсекает дубликаты и возвращает только неозвученное продолжение,
    если фраза расширилась (например, догрузилась 2-я строка субтитров).
    """
    if not new_phrase:
        return ""

    new_core = new_phrase.rstrip(".!?,;:—- ").lower()

    for old in history:
        if is_similar(new_phrase, old):
            return ""

        old_core = old.rstrip(".!?,;:—- ").lower()
        if len(old_core) < 6 or len(new_core) < 6:
            continue

        # Случай 1: новая фраза — это старая + продолжение -> озвучиваем только хвост
        if len(new_core) > len(old_core) + 4:
            prefix_ratio = SequenceMatcher(None, old_core, new_core[:len(old_core)]).ratio()
            if prefix_ratio >= 0.80:
                tail = new_phrase[len(old_core):].lstrip(" ,.:;!?—-")
                if len(re.findall(r"[а-яё]", tail.lower())) >= 2:
                    return tail[0].upper() + tail[1:]
                return ""

        # Случай 2: новая фраза — это обрезок уже озвученной -> пропускаем
        if len(old_core) > len(new_core) + 4:
            prefix_ratio = SequenceMatcher(None, new_core, old_core[:len(new_core)]).ratio()
            if prefix_ratio >= 0.80:
                return ""

    return new_phrase

def group_ocr_lines(results) -> list[str]:
    """Группирует блоки EasyOCR по строкам (Y) и отсекает мусор с низкой уверенностью."""
    if not results:
        return []

    items = []
    for bbox, text, conf in results:
        if conf < 0.30:
            continue
        x_min = min(p[0] for p in bbox)
        y_center = sum(p[1] for p in bbox) / 4.0
        height = max(p[1] for p in bbox) - min(p[1] for p in bbox)
        items.append((y_center, x_min, height, text.strip()))

    if not items:
        return []

    items.sort(key=lambda x: x[0])
    lines, current_line = [], [items[0]]

    for item in items[1:]:
        avg_y = sum(x[0] for x in current_line) / len(current_line)
        avg_h = sum(x[2] for x in current_line) / len(current_line)
        if abs(item[0] - avg_y) < max(18, avg_h * 0.65):
            current_line.append(item)
        else:
            current_line.sort(key=lambda x: x[1])
            lines.append(" ".join(x[3] for x in current_line))
            current_line = [item]

    current_line.sort(key=lambda x: x[1])
    lines.append(" ".join(x[3] for x in current_line))

    merged = []
    for line in lines:
        if merged and ":" not in line[:28]:
            merged[-1] += " " + line
        else:
            merged.append(line)
    return merged


def clean_phrase(raw_text: str) -> str:
    """Пропускает ТОЛЬКО реплики формата 'Имя: фраза', отсекая интерфейс и мусор."""
    raw_text = raw_text.strip()

    if ":" not in raw_text:
        return ""

    speaker, phrase = raw_text.split(":", 1)
    speaker = speaker.strip()
    phrase = phrase.strip()

    if not (2 <= len(speaker) <= 28):
        return ""
    if re.search(r"\d", speaker) or len(re.findall(r"[а-яё]", speaker.lower())) < 2:
        return ""

    phrase = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", phrase)
    phrase = re.sub(r"[~{}[\]<>|#_`'\"«»]", "", phrase)
    phrase = phrase.replace(";", ",").replace(":", ",")
    phrase = re.sub(r"\s+([,.!?])", r"\1", phrase)
    phrase = re.sub(r"[\s,:;\-—]+$", "", phrase)
    phrase = re.sub(r"^[\s\-—:.,]+", "", phrase)
    phrase = re.sub(r"\s{2,}", " ", phrase).strip()

    rus_chars = len(re.findall(r"[а-яё]", phrase.lower()))
    total_chars = len(re.sub(r"\s+", "", phrase))
    if rus_chars < 2 or total_chars == 0 or (rus_chars / total_chars) < 0.65:
        return ""

    phrase = phrase[0].upper() + phrase[1:].lower()

    if phrase[-1] not in ".!?":
        phrase += "."

    return phrase


def estimate_fix_duration(ref_sec: float, clean_text: str, speed: float) -> float | None:
    if len(clean_text) > 120:
        return None

    syllables = max(len(re.findall(r"[аеёиоуыэюя]", clean_text.lower())), 2)
    punct_pauses = len(re.findall(r"[,.;:!?—-]", clean_text))

    # Более плотный расчёт: меньше лишнего времени на растягивание гласных
    gen_sec = (syllables * 0.17 + punct_pauses * 0.12) / speed + 0.25
    if "?" in clean_text:
        gen_sec += 0.12

    return min(ref_sec + max(gen_sec, 0.70), 28.0)


def trim_silence(
    wav: np.ndarray,
    sr: int,
    threshold: float = 0.012,
    keep_head_sec: float = 0.015,
    keep_tail_sec: float = 0.12,
) -> np.ndarray:
    """Срезает тишину и в начале, и в конце, оставляя плавный fade-in / fade-out."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    active = np.where(np.abs(wav) > threshold)[0]
    if len(active) == 0:
        return wav

    start_idx = max(0, int(active[0]) - int(sr * keep_head_sec))
    end_idx = min(len(wav), int(active[-1]) + int(sr * keep_tail_sec))
    trimmed = wav[start_idx:end_idx].copy()

    fade_in = min(int(sr * 0.01), len(trimmed))
    if fade_in > 0:
        trimmed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)

    fade_out = min(int(sr * 0.02), len(trimmed))
    if fade_out > 0:
        trimmed[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    return trimmed


class TTSWorker:
    def __init__(self):
        if not os.path.exists(REF_FILE):
            raise FileNotFoundError(f"Не найден референсный файл: {REF_FILE}")

        print("[TTS] Загрузка Misha24-10/F5-TTS_RUSSIAN...")
        ckpt_path = hf_hub_download(
            repo_id="Misha24-10/F5-TTS_RUSSIAN",
            filename="F5TTS_v1_Base_v2/model_last_inference.safetensors",
        )
        vocab_path = hf_hub_download(
            repo_id="Misha24-10/F5-TTS_RUSSIAN",
            filename="F5TTS_v1_Base/vocab.txt",
        )

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=ckpt_path,
            vocab_file=vocab_path,
            device=self.device,
        )

        print("[TTS] Загрузка расстановщика ударений RUAccent...")
        self.accentizer = RUAccent()
        self.accentizer.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)

        print(f"[TTS] Предобработка референса + {REF_PAD_SEC:.2f}с тишины в конец (в RAM)...")
        ref_audio_tmp, ref_text_clean = preprocess_ref_audio_text(REF_FILE, REF_TEXT)

        data, sr = sf.read(ref_audio_tmp, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        padded = np.concatenate([data, np.zeros(int(sr * REF_PAD_SEC), dtype=np.float32)])
        self.ref_sec = len(padded) / sr

        # Держим референс в памяти уже в 24 кГц, чтобы не читать диск на каждой фразе
        ref_tensor = torch.from_numpy(padded).unsqueeze(0)
        if sr != 24000:
            ref_tensor = torchaudio.functional.resample(ref_tensor, sr, 24000)
            sr = 24000
        self.ref_audio_tuple = (ref_tensor, sr)

        ref_text_clean = ref_text_clean.strip()
        if ref_text_clean and ref_text_clean[-1] not in ".!?":
            ref_text_clean += "."
        self.ref_text = self.accentizer.process_all(ref_text_clean) + " "
        print(f"[TTS] Референс ({self.ref_sec:.2f}с): {self.ref_text.strip()}")

        # Автоподбор оптимального dtype (bfloat16 -> float16 -> float32/TF32) + прогрев GPU
        self.amp_dtype = None
        if self.device == "cuda":
            candidates = (
                [torch.bfloat16, torch.float16, None]
                if torch.cuda.is_bf16_supported()
                else [torch.float16, None]
            )
        else:
            candidates = [None]

        # TF32 без bfloat16, чтобы не портить фазу в вокодере Vocos
        self.amp_dtype = None
        print("[TTS] Прогрев GPU (float32 + TF32)...")
        self._synthesize_raw(
            "Пров+ерка св+язи.",
            nfe_step=F5_NFE_STEP,
            speed=F5_BASE_SPEED,
            fix_dur=estimate_fix_duration(self.ref_sec, "Проверка связи.", F5_BASE_SPEED),
        )

        self.text_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.audio_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.running = True

        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()
        print("[TTS] Готов к работе!")

    def _synthesize_raw(self, accented_text: str, nfe_step: int, speed: float, fix_dur: float | None):
        batches = [accented_text] if len(accented_text) <= 135 else chunk_text(accented_text, max_chars=135)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if (self.device == "cuda" and self.amp_dtype is not None)
            else nullcontext()
        )
        with gpu_lock, torch.inference_mode(), amp_ctx:
            res = infer_batch_process(
                ref_audio=self.ref_audio_tuple,
                ref_text=self.ref_text,
                gen_text_batches=batches,
                model_obj=self.tts.ema_model,
                vocoder=self.tts.vocoder,
                mel_spec_type=self.tts.mel_spec_type,
                nfe_step=nfe_step,
                speed=speed,
                fix_duration=fix_dur,
                device=self.tts.device,
                progress=None,
            )
            if inspect.isgenerator(res):
                return next(res)
            return res

    def enqueue(self, text: str, ocr_ms: float):
        if self.text_queue.full():
            try:
                self.text_queue.get_nowait()
            except queue.Empty:
                pass
        self.text_queue.put((text, ocr_ms))

    def _synth_loop(self):
        while self.running:
            try:
                text, ocr_ms = self.text_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                speed = F5_CATCHUP_SPEED if self.text_queue.qsize() >= 2 else F5_BASE_SPEED
                nfe_step = F5_SHORT_NFE_STEP if len(text) < 25 else F5_NFE_STEP
                accented_text = self.accentizer.process_all(text)
                fix_dur = estimate_fix_duration(self.ref_sec, text, speed)

                t0 = time.perf_counter()
                wav, sr, _ = self._synthesize_raw(accented_text, nfe_step, speed, fix_dur)
                tts_ms = (time.perf_counter() - t0) * 1000

                wav = trim_silence(wav, sr, threshold=0.012, keep_head_sec=0.015, keep_tail_sec=0.12)
                if wav.ndim == 1:
                    wav = np.column_stack((wav, wav))
                wav = np.ascontiguousarray(wav, dtype=np.float32)

                q_info = f"Q:{self.text_queue.qsize()}/{self.audio_queue.qsize()}"
                dur_info = f"{fix_dur - self.ref_sec:.2f}s" if fix_dur else "auto"
                log_msg = f"[{q_info} | budg:{dur_info} | OCR:{ocr_ms:.0f}мс | F5:{tts_ms:.0f}мс]: {accented_text}"
                self.audio_queue.put((wav, sr, log_msg))
            except Exception:
                print("[TTS Синтез Ошибка]:")
                traceback.print_exc()

    def _play_loop(self):
        stream = None
        current_sr = None
        try:
            while self.running:
                try:
                    wav, sr, log_msg = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                try:
                    if stream is None or current_sr != sr:
                        if stream is not None:
                            stream.stop()
                            stream.close()
                        stream = sd.OutputStream(
                            samplerate=sr,
                            channels=2,
                            device=AUDIO_DEVICE,
                            dtype="float32",
                            latency="low",
                        )
                        stream.start()
                        current_sr = sr

                    print(log_msg)
                    stream.write(wav)
                except Exception:
                    print("[TTS Звук Ошибка]:")
                    traceback.print_exc()
        finally:
            if stream is not None:
                stream.stop()
                stream.close()


def main():
    grabber = FrameGrabber(DEVICE_INDEX, CAPTURE_WIDTH, CAPTURE_HEIGHT)
    roi = get_roi(grabber)

    print(f"[OCR] Зона субтитров: {roi}")
    print("[OCR] Загрузка EasyOCR на GPU...")
    ocr = easyocr.Reader(["ru"], gpu=torch.cuda.is_available())
    tts = TTSWorker()

    spoken_history = deque(maxlen=10)
    last_ocr_frame = None
    candidate_frame = None
    incomplete_retries = 0

    print("\n>>> Мониторинг запущен (Ctrl+C для выхода). <<<\n")
    try:
        while True:
            t_start = time.perf_counter()
            frame = grabber.get_frame()
            if frame is None:
                time.sleep(0.03)
                continue

            crop = frame[roi["y1"]:roi["y2"], roi["x1"]:roi["x2"]]
            processed = preprocess_image(crop)

            if np.mean(processed) > 254.0:
                last_ocr_frame = None
                candidate_frame = None
                incomplete_retries = 0
                time.sleep(SCAN_INTERVAL)
                continue

            # Картинка не менялась с прошлого распознавания
            if (
                last_ocr_frame is not None
                and last_ocr_frame.shape == processed.shape
                and np.count_nonzero(processed != last_ocr_frame) < DIFF_PIXELS_THRESHOLD
            ):
                candidate_frame = None
                time.sleep(SCAN_INTERVAL)
                continue

            # Дебаунс ДО запуска OCR
            if (
                candidate_frame is None
                or candidate_frame.shape != processed.shape
                or np.count_nonzero(processed != candidate_frame) >= DIFF_PIXELS_THRESHOLD
            ):
                candidate_frame = processed
                time.sleep(DEBOUNCE_INTERVAL)
                continue

            tight = crop_to_text(processed, pad=12)
            if tight is None:
                time.sleep(SCAN_INTERVAL)
                continue

            t_ocr = time.perf_counter()
            with gpu_lock, torch.inference_mode():
                results = ocr.readtext(tight, detail=1)
            ocr_ms = (time.perf_counter() - t_ocr) * 1000

            lines = group_ocr_lines(results)

            # Если строка оборвалась на запятой/тире — ждём 100 мс и перечитываем 1 раз
            if (
                lines
                and incomplete_retries < 1
                and any(l.rstrip().endswith((",", ":", "—", "-")) for l in lines)
            ):
                incomplete_retries += 1
                candidate_frame = None
                time.sleep(0.10)
                continue

            last_ocr_frame = processed
            candidate_frame = None
            incomplete_retries = 0

            for line in lines:
                phrase = clean_phrase(line)
                if not phrase:
                    continue

                to_speak = extract_new_tail(phrase, spoken_history)
                if to_speak:
                    spoken_history.append(phrase)
                    tts.enqueue(to_speak, ocr_ms)

            elapsed = time.perf_counter() - t_start
            time.sleep(max(0.01, SCAN_INTERVAL - elapsed))

    except KeyboardInterrupt:
        print("\nОстановка...")
    except Exception:
        print("\n[КРИТИЧЕСКАЯ ОШИБКА]:")
        traceback.print_exc()
    finally:
        tts.running = False
        grabber.stop()


if __name__ == "__main__":
    main()
