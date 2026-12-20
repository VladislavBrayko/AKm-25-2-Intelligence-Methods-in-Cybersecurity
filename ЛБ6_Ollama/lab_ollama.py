from pathlib import Path
import time
from ollama import chat, generate
from PIL import Image, ImageDraw

MODELS = [
    "qwen3-vl:4b",
    "qwen3.5:9b",
]

RESULTS_DIR = Path("results")
IMAGE_PATH = Path("assets/sample.png")


def prepare_image(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        img = Image.new("RGB", (600, 320), color=(28, 36, 52))
        draw = ImageDraw.Draw(img)
        draw.rectangle([25, 25, 575, 295], outline=(96, 165, 250), width=3)
        draw.text((60, 95), "OLLAMA MULTIMODAL TEST", fill=(255, 255, 255))
        draw.text((60, 145), "Model check: 2026", fill=(148, 163, 184))
        img.save(path)
    return str(path)


def run_4a_chat(model: str) -> str:
    t0 = time.perf_counter()
    messages = [
        {"role": "user", "content": "Поясни простими словами, навіщо потрібен локальний запуск LLM."},
    ]
    r1 = chat(model=model, messages=messages)
    a1 = r1["message"]["content"]
    messages.append({"role": "assistant", "content": a1})

    messages.append({"role": "user", "content": "Назви два головні плюси такого підходу."})
    r2 = chat(model=model, messages=messages)
    a2 = r2["message"]["content"]
    dt = time.perf_counter() - t0

    return (
        f"[4a. ЧАТ-БОТ] ({dt:.2f} с)\n"
        f"Запит 1: {messages[0]['content']}\nВідповідь 1:\n{a1}\n\n"
        f"Запит 2: {messages[2]['content']}\nВідповідь 2:\n{a2}\n"
    )


def run_4b_generate(model: str) -> str:
    t0 = time.perf_counter()
    prompt = "Склади короткий план із 4 кроків для перевірки вебдодатка на базові вразливості."
    r = generate(model=model, prompt=prompt)
    dt = time.perf_counter() - t0

    return (
        f"[4b. ГЕНЕРАЦІЯ ТЕКСТУ] ({dt:.2f} с)\n"
        f"Промпт: {prompt}\nВідповідь:\n{r['response']}\n"
    )


def run_4c_multimodal(model: str, img_path: str) -> str:
    t0 = time.perf_counter()
    prompt = "Що зображено на картинці? Вкажи кольори, фігури та весь текст."
    r = chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [img_path],
            }
        ],
    )
    dt = time.perf_counter() - t0

    return (
        f"[4c. MULTIMODAL DATA] ({dt:.2f} с)\n"
        f"Зображення: {img_path}\nПромпт: {prompt}\nВідповідь:\n{r.message.content}\n"
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    img_path = prepare_image(IMAGE_PATH)

    for model in MODELS:
        print(f"--- Запуск {model} ---")
        t_start = time.perf_counter()
        content = "\n".join([
            f"МОДЕЛЬ: {model}\n",
            run_4a_chat(model),
            run_4b_generate(model),
            run_4c_multimodal(model, img_path),
            f"ЗАГАЛЬНИЙ ЧАС: {time.perf_counter() - t_start:.2f} с\n",
        ])
        filename = RESULTS_DIR / f"{model.replace(':', '_')}.txt"
        filename.write_text(content, encoding="utf-8")
        print(f"Збережено: {filename}")


if __name__ == "__main__":
    main()