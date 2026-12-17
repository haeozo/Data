import json
import os
import threading
import tkinter as tk
from tkinter import ttk

from src.desktop.client import ApiClient, ApiError

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


class PodcastDesktopApp:

  def __init__(self, root: tk.Tk) -> None:
    self.root = root
    self.root.title("Клиент сервиса анализа подкастов")
    self.root.geometry("760x620")

    self.api_url_var = tk.StringVar(value=DEFAULT_API_URL)
    self.group_var = tk.StringVar(value="us")
    self.limit_var = tk.StringVar(value="5")

    self.region_var = tk.StringVar(value="us")
    self.date_var = tk.StringVar(value="2025-05-12")
    self.duration_ms_var = tk.StringVar(value="1800000")
    self.episodes_var = tk.StringVar(value="120")
    self.explicit_var = tk.BooleanVar(value=False)
    self.description_var = tk.StringVar(value="Интервью с гостем выпуска")

    self.status_var = tk.StringVar(value="Готово к работе")
    self.buttons: list[ttk.Button] = []

    self._build_ui()

  def _build_ui(self) -> None:
    pad = {"padx": 8, "pady": 4}

    top_frame = ttk.LabelFrame(self.root, text="Подключение и параметры")
    top_frame.pack(fill="x", padx=10, pady=(10, 5))

    ttk.Label(top_frame, text="API URL:").grid(
        row=0, column=0, sticky="w", **pad
    )
    ttk.Entry(top_frame, textvariable=self.api_url_var, width=42).grid(
        row=0, column=1, sticky="ew", **pad
    )

    ttk.Label(top_frame, text="Группа:").grid(row=0, column=2, sticky="w", **pad)
    ttk.Entry(top_frame, textvariable=self.group_var, width=14).grid(
        row=0, column=3, sticky="w", **pad
    )

    ttk.Label(top_frame, text="Limit:").grid(row=0, column=4, sticky="w", **pad)
    ttk.Entry(top_frame, textvariable=self.limit_var, width=6).grid(
        row=0, column=5, sticky="w", **pad
    )

    predict_frame = ttk.LabelFrame(
        self.root, text="Данные для предсказания (/predict)"
    )
    predict_frame.pack(fill="x", padx=10, pady=5)

    ttk.Label(predict_frame, text="region:").grid(
        row=0, column=0, sticky="w", **pad
    )
    ttk.Entry(predict_frame, textvariable=self.region_var, width=16).grid(
        row=0, column=1, sticky="w", **pad
    )

    ttk.Label(predict_frame, text="date:").grid(
        row=0, column=2, sticky="w", **pad
    )
    ttk.Entry(predict_frame, textvariable=self.date_var, width=16).grid(
        row=0, column=3, sticky="w", **pad
    )

    ttk.Label(predict_frame, text="duration_ms:").grid(
        row=0, column=4, sticky="w", **pad
    )
    ttk.Entry(predict_frame, textvariable=self.duration_ms_var, width=16).grid(
        row=0, column=5, sticky="w", **pad
    )

    ttk.Label(predict_frame, text="show_total_episodes:").grid(
        row=1, column=0, sticky="w", **pad
    )
    ttk.Entry(predict_frame, textvariable=self.episodes_var, width=16).grid(
        row=1, column=1, sticky="w", **pad
    )

    ttk.Checkbutton(
        predict_frame, text="explicit", variable=self.explicit_var
    ).grid(row=1, column=2, sticky="w", **pad)

    ttk.Label(predict_frame, text="description:").grid(
        row=1, column=3, sticky="w", **pad
    )
    ttk.Entry(predict_frame, textvariable=self.description_var, width=32).grid(
        row=1, column=4, columnspan=2, sticky="ew", **pad
    )

    btn_frame = ttk.Frame(self.root)
    btn_frame.pack(fill="x", padx=10, pady=6)

    btn_health = ttk.Button(btn_frame, text="Health")
    
    btn_group = ttk.Button(btn_frame, text="Group Stats")
    btn_top = ttk.Button(btn_frame, text="Top Features")
    btn_predict = ttk.Button(btn_frame, text="Predict")

    btn_health.configure(
        command=lambda: self._run_async(btn_health, "GET /health", self._call_health)
    )
    btn_group.configure(
        command=lambda: self._run_async(
            btn_group, "GET /groups/{name}/stats", self._call_group_stats
        )
    )
    btn_top.configure(
        command=lambda: self._run_async(
            btn_top, "GET /features/top", self._call_top_features
        )
    )
    btn_predict.configure(
        command=lambda: self._run_async(
            btn_predict, "POST /predict", self._call_predict
        )
    )

    self.buttons = [btn_health, btn_group, btn_top, btn_predict]
    for idx, btn in enumerate(self.buttons):
      btn.grid(row=0, column=idx, padx=(0, 8), pady=2)

    out_frame = ttk.LabelFrame(self.root, text="Ответ сервера / сообщение")
    out_frame.pack(fill="both", expand=True, padx=10, pady=(4, 6))

    self.output_text = tk.Text(out_frame, wrap="word", height=16)
    self.output_text.pack(fill="both", expand=True, padx=6, pady=6)

    status_bar = ttk.Label(
        self.root,
        textvariable=self.status_var,
        relief="sunken",
        anchor="w",
        padding=(8, 4),
    )
    status_bar.pack(fill="x", side="bottom")

  def _set_buttons_state(self, active_btn: ttk.Button, enabled: bool) -> None:
    state = "normal" if enabled else "disabled"
    active_btn.configure(state=state)

  def _append_output(self, text: str) -> None:
    self.output_text.delete("1.0", "end")
    self.output_text.insert("1.0", text)

  def _build_client(self) -> ApiClient:
    base_url = self.api_url_var.get().strip() or DEFAULT_API_URL
    return ApiClient(base_url=base_url, timeout=15.0)

  def _call_health(self) -> dict:
    return self._build_client().health()

  def _call_group_stats(self) -> dict:
    group = self.group_var.get().strip()
    return self._build_client().group_stats(group)

  def _call_top_features(self) -> dict:
    limit = int(self.limit_var.get().strip())
    return self._build_client().top_features(limit=limit)

  def _call_predict(self) -> dict:
    duration_ms = int(self.duration_ms_var.get().strip())
    episodes = int(self.episodes_var.get().strip())
    payload = {
        "region": self.region_var.get().strip(),
        "date": self.date_var.get().strip(),
        "duration_ms": duration_ms,
        "show_total_episodes": episodes,
        "explicit": bool(self.explicit_var.get()),
        "description": self.description_var.get().strip(),
    }
    return self._build_client().predict(payload)

  def _run_async(self, btn: ttk.Button, label: str, worker_fn) -> None:
    self._set_buttons_state(btn, False)
    self.status_var.set(f"Выполняется запрос: {label}...")

    def _task() -> None:
      try:
        result = worker_fn()
        formatted = json.dumps(result, ensure_ascii=False, indent=2)
        self.root.after(0, lambda: self._on_success(btn, label, formatted))
      except ValueError as exc:
        msg = f"Ошибка ввода данных: {exc}"
        self.root.after(0, lambda: self._on_error(btn, msg))
      except ApiError as exc:
        msg = str(exc)
        self.root.after(0, lambda: self._on_error(btn, msg))
      except Exception as exc:
        msg = f"Непредвиденная ошибка: {exc}"
        self.root.after(0, lambda: self._on_error(btn, msg))

    threading.Thread(target=_task, daemon=True).start()

  def _on_success(self, btn: ttk.Button, label: str, formatted: str) -> None:
    self._append_output(formatted)
    self.status_var.set(f"Успешно: {label}")
    self._set_buttons_state(btn, True)

  def _on_error(self, btn: ttk.Button, message: str) -> None:
    self._append_output(message)
    self.status_var.set(f"Ошибка: {message[:100]}")
    self._set_buttons_state(btn, True)


def main() -> None:
  root = tk.Tk()
  PodcastDesktopApp(root)
  root.mainloop()


if __name__ == "__main__":
  main()