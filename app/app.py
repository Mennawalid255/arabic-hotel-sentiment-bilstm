import json
import pickle
import re
import tempfile
import zipfile
from pathlib import Path

import gradio as gr
import keras
from keras.preprocessing.sequence import pad_sequences


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = next(
    path
    for path in (
        ROOT / "results" / "bilstm_best.keras",
        ROOT / "results" / "bilstm_best_70.keras",
    )
    if path.exists()
)
TOKENIZER_PATH = ROOT / "artifacts" / "tokenizer.pkl"
PREPROCESSING_PATH = ROOT / "artifacts" / "preprocessing_config.json"


with PREPROCESSING_PATH.open(encoding="utf-8") as config_file:
    PREPROCESSING_CONFIG = json.load(config_file)

with TOKENIZER_PATH.open("rb") as tokenizer_file:
    TOKENIZER = pickle.load(tokenizer_file)


def load_saved_model():
    """Load the saved model after removing a null field unknown to local Keras."""
    with zipfile.ZipFile(MODEL_PATH, "r") as source:
        model_config = json.loads(source.read("config.json"))

        def remove_null_quantization_config(value):
            if isinstance(value, dict):
                if value.get("quantization_config", "missing") is None:
                    value.pop("quantization_config")
                # Newer Keras stores initializer axis metadata that older
                # Keras versions do not use or recognize.
                value.pop("input_axes", None)
                value.pop("output_axes", None)
                for child in value.values():
                    remove_null_quantization_config(child)
            elif isinstance(value, list):
                for child in value:
                    remove_null_quantization_config(child)

        remove_null_quantization_config(model_config)

        with tempfile.TemporaryDirectory(prefix="hotel_sentiment_") as temp_dir:
            compatible_path = Path(temp_dir) / MODEL_PATH.name
            with zipfile.ZipFile(compatible_path, "w", zipfile.ZIP_DEFLATED) as target:
                for item in source.infolist():
                    data = (
                        json.dumps(model_config).encode("utf-8")
                        if item.filename == "config.json"
                        else source.read(item.filename)
                    )
                    target.writestr(item, data)
            return keras.models.load_model(compatible_path, compile=False)


MODEL = load_saved_model()

DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
NON_ARABIC = re.compile(r"[^\u0621-\u064A\s]")
REPEATS = re.compile(r"(.)\1{2,}")
URLS = re.compile(r"http\S+|www\.\S+")


def clean_review(text):
    """Apply the same Arabic normalization used before model training."""
    text = str(text or "")
    text = URLS.sub(" ", text)
    text = DIACRITICS.sub("", text)
    text = NON_ARABIC.sub(" ", text)
    text = re.sub(r"[إأآ]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = REPEATS.sub(r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def analyze_review(text):
    if not str(text or "").strip():
        return "من فضلك اكتبي مراجعة الأول عشان أقدر أحللها."

    cleaned = clean_review(text)
    if not cleaned:
        return "المراجعة محتاجه تحتوي على كلمات عربية عشان الموديل يحللها."

    sequences = TOKENIZER.texts_to_sequences([cleaned])
    padded = pad_sequences(
        sequences,
        maxlen=PREPROCESSING_CONFIG["MAX_LEN"],
        padding=PREPROCESSING_CONFIG["padding"],
        truncating=PREPROCESSING_CONFIG["truncating"],
    )
    score = float(MODEL.predict(padded, verbose=0)[0][0])
    positive_class = PREPROCESSING_CONFIG["label_map"]["positive"]
    predicted_class = int(score >= 0.5)
    confidence = score if predicted_class == positive_class else 1 - score

    if predicted_class == positive_class:
        return (
            "### 😊 الانطباع إيجابي\n"
            f"درجة النموذج: **{confidence:.1%}**"
        )
    return (
        "### 😞 الانطباع سلبي\n"
        f"درجة النموذج: **{confidence:.1%}**"
    )


PAGE_CSS = """
html,
body,
body.dark,
.dark body,
#root {
    background: #f4f8f5 !important;
    color-scheme: light !important;
}

body,
body.dark,
.dark body {
    background-color: #f4f8f5 !important;
    color-scheme: light !important;
}

.gradio-container,
.dark .gradio-container {
    max-width: 1080px !important;
    width: 100% !important;
    min-height: 100vh;
    box-sizing: border-box;
    margin: 0 auto !important;
    padding: 24px 28px 36px !important;
    direction: rtl;
    text-align: right;
    color: #183b36 !important;
    background: #f4f8f5 !important;
    color-scheme: light !important;
    --body-background-fill: #f4f8f5;
    --background-fill-primary: #f4f8f5;
    --background-fill-secondary: #ffffff;
    --block-background-fill: #ffffff;
    --input-background-fill: #f8faf8;
    --body-text-color: #183b36;
    --body-text-color-subdued: #6b817b;
}

.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container label {
    text-align: right;
}

.topbar {
    align-items: center;
    background: #ffffff;
    border: 1px solid #e4eee8;
    border-radius: 16px;
    padding: 12px 20px;
}

.brand p {
    margin: 0;
    color: #6b817b;
    font-size: 13px;
}

.badge p {
    margin: 0;
    padding: 7px 13px;
    border-radius: 999px;
    background: #e4f2ec;
    color: #147b68;
    font-size: 13px;
}

.hero-kicker,
.hero-title,
.hero-subtitle {
    text-align: center;
}

.hero-kicker {
    margin-top: 16px;
    color: #147b68;
    font-size: 13px;
}

.hero-title {
    margin: 0;
    padding: 4px 12px 8px;
    text-align: center;
}

.hero-title h1,
.hero-subtitle p {
    text-align: center;
}

.hero-title h1 {
    margin: 0 0 6px;
    color: #183b36;
    font-size: 34px;
}

.hero-kicker p,
.hero-subtitle p {
    margin: 0;
    color: #6b817b;
}

.hero-subtitle {
    margin-bottom: 16px;
}

.review-card {
    max-width: 760px;
    margin: 0 auto;
    padding: 24px;
    border: 1px solid #dce8e2;
    border-radius: 22px;
    background: #ffffff;
    box-shadow: 0 12px 36px rgba(24, 59, 54, 0.07);
}

.review-input textarea {
    background: #f8faf8 !important;
    border-color: #dce8e2 !important;
    color: #183b36 !important;
}

.analyze-btn,
.analyze-btn button {
    background: #147b68 !important;
    border-color: #147b68 !important;
    color: #ffffff !important;
}

.sample-button,
.sample-button button {
    background: #e4f2ec !important;
    border-color: #dce8e2 !important;
    color: #147b68 !important;
}

.muted-copy p {
    margin-top: -8px;
    color: #6b817b;
    font-size: 13px;
}

.char-count p {
    margin-top: -8px;
    color: #6b817b;
    font-size: 12px;
    text-align: left;
}

.sample-label p {
    margin-bottom: 0;
    color: #6b817b;
    font-size: 13px;
}

.result-card {
    padding: 16px 18px;
    border: 1px solid #e4eee8;
    border-radius: 16px;
    background: #f4f8f5;
}

.result-card p {
    margin: 0;
}

.footer-note p {
    color: #6b817b;
    font-size: 12px;
    text-align: center;
}

@media (max-width: 640px) {
    .gradio-container {
        padding: 14px 12px 24px !important;
    }

    .review-card {
        padding: 18px 14px;
    }

    .hero-title {
        padding: 22px 8px 16px;
    }

    .hero-title h1 {
        font-size: 28px;
    }
}
"""


def count_characters(text):
    return f"{len(text or '')} / 500"


with gr.Blocks(title="تحليل مراجعات الفنادق العربية") as demo:
    with gr.Row(elem_classes="topbar"):
        gr.Markdown(
            "**تحليل مشاعر المراجعات**\n\nBiLSTM · عربي · فنادق",
            elem_classes="brand",
        )
        gr.Markdown("تحليل عربي", elem_classes="badge")

    gr.Markdown("ذكاء يفهم ما وراء الكلمات", elem_classes="hero-kicker")
    gr.Markdown("# رأيك يهمنا", elem_classes="hero-title")
    gr.Markdown(
        "حلّل مراجعات الفنادق العربية باستخدام نموذج تعلم عميق.",
        elem_classes="hero-subtitle",
    )

    with gr.Column(elem_classes="review-card"):
        gr.Markdown("### اكتب مراجعتك")
        gr.Markdown("اكتب مراجعتك باللغة العربية لتحليلها.", elem_classes="muted-copy")

        review_input = gr.Textbox(
            label=None,
            placeholder="مثال: الفندق كان نظيفًا والموظفون متعاونون...",
            lines=4,
            max_lines=8,
            max_length=500,
            rtl=True,
            show_label=False,
            elem_classes="review-input",
        )
        char_count = gr.Markdown("0 / 500", elem_classes="char-count")

        with gr.Row():
            gr.Markdown("جرّب مثالًا:", elem_classes="sample-label")
            positive_example = gr.Button("مثال إيجابي", size="sm", elem_classes="sample-button")
            negative_example = gr.Button("مثال سلبي", size="sm", elem_classes="sample-button")

        analyze_button = gr.Button(
            "حلّل المراجعة",
            variant="primary",
            size="lg",
            elem_classes="analyze-btn",
        )

        gr.Markdown("### نتيجة التحليل")
        result_output = gr.Markdown(
            "النتيجة ستظهر هنا بعد تحليل المراجعة.",
            elem_classes="result-card",
        )

    gr.Markdown(
        "النتيجة تقدير آلي للمشاعر وقد لا تعكس كل تفاصيل التجربة.",
        elem_classes="footer-note",
    )

    review_input.input(
        fn=count_characters,
        inputs=review_input,
        outputs=char_count,
    )
    positive_example.click(
        fn=lambda: "الفندق كان نظيفًا والموظفون متعاونون والخدمة ممتازة.",
        inputs=[],
        outputs=review_input,
    )
    negative_example.click(
        fn=lambda: "الغرفة لم تكن نظيفة والخدمة كانت سيئة والموظفون غير متعاونين.",
        inputs=[],
        outputs=review_input,
    )
    analyze_button.click(
        fn=analyze_review,
        inputs=review_input,
        outputs=result_output,
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=PAGE_CSS,
        server_port=7861,
    )
