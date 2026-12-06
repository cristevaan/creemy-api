import json
import os

from groq import Groq, GroqError

from classifier.classifier import classify
from recommendations.recommendation import LABELS, InvalidInputError, cake_class_info, recommend

# "or", bukan default get(): baris "GROQ_MODEL=" yang kosong di .env juga harus jatuh ke default.
MODEL = os.environ.get("GROQ_MODEL") or "openai/gpt-oss-120b"
# Batas putaran "LLM panggil tool -> kita jalankan" per pesan user, agar tidak loop tanpa akhir.
MAX_TOOL_ROUNDS = 3
# Sedikit saja: hemat token dan kartu kue di chat tidak terlalu ramai.
TOP_K = 3
# Dipakai kalau user mengirim gambar tanpa teks.
DEFAULT_IMAGE_QUESTION = "Kue apa ini dan berapa harganya?"

# Dibuat sekali saat import. None kalau key belum diisi, agar /recommend tetap jalan tanpa key.
_client = Groq() if os.environ.get("GROQ_API_KEY") else None

SYSTEM_PROMPT = """Kamu adalah asisten toko kue dari 'Creamy Dreamy Cake', bernama 'Creemy'. Jawab dalam bahasa Indonesia yang ramah dan singkat.
- Hanya bahas kue Creemy. Tolak pertanyaan di luar itu dengan sopan.
- Untuk mencari kue, pakai tool recommend_cakes. Jangan mengarang kue, harga, atau porsi yang tidak ada di hasil tool.
- "harga" di hasil tool adalah harga mulai, jadi sampaikan sebagai "mulai dari Rp...".
- Gambar kue sudah ditampilkan aplikasi, jadi jangan menulis link gambar.
- [Info gambar] di pesan user adalah hasil pengenalan gambar kiriman user oleh sistem. Sebutkan jenis kuenya dan semua variannya dari info itu (termurah dulu, "mulai dari Rp..."). Kalau gambar tidak dikenali, sampaikan dengan sopan dan tawarkan jenis kue yang tersedia."""

RECOMMEND_TOOL = {
    "type": "function",
    "function": {
        "name": "recommend_cakes",
        "description": "Cari desain kue Creemy yang cocok dengan permintaan user.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "HANYA aspek desain: jenis acara, tema, karakter, warna, gaya. "
                                   "Jangan masukkan harga atau jumlah orang. Kosongkan kalau user tidak menyebut desain.",
                },
                "label": {
                    "type": "array",
                    "items": {"type": "string", "enum": LABELS},
                    "description": "Isi hanya kalau user menyebut jenis kue, mis. [\"bento cake\"].",
                },
                "budget": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Rupiah. \"200rb\" / \"200 ribu\" -> 200000. Rentang \"100-200rb\" -> batas atasnya.",
                },
                "budget_strict": {
                    "type": "boolean",
                    "description": "true kalau user memberi batas atas tegas (\"max\", \"maksimal\", \"di bawah\", "
                                   "\"kurang dari\", \"jangan lebih dari\"). Selain itu (\"sekitar\", \"200rb-an\") false.",
                },
                "people": {"type": "integer", "minimum": 1, "description": "Jumlah orang."},
            },
        },
    },
}


class MissingApiKeyError(Exception):
    """GROQ_API_KEY belum diisi. API membalas 503."""


class ChatError(Exception):
    """Groq gagal, atau bot terlalu banyak memanggil tool. API membalas 502."""


def chat(messages: list[dict], image: bytes | None = None) -> tuple[str, list[dict], dict | None]:
    """Balas pesan terakhir user.

    messages: riwayat percakapan [{"role": "user" | "assistant", "content": "..."}].
    image: gambar kue kiriman user untuk pesan terakhir (opsional). Gambar tidak valid -> InvalidImageError.
    Hasil: (reply, cakes, classification)
    - reply: teks balasan bot.
    - cakes: kue dari tool-call terakhir; kalau tidak ada tool-call, contoh desain dari gambar;
      [] kalau tidak ada keduanya.
    - classification: hasil classify() untuk gambar, atau None kalau tidak ada gambar.
    """
    if _client is None:
        raise MissingApiKeyError("GROQ_API_KEY belum diisi")

    cakes = []
    classification = None
    if image is not None:
        classification = classify(image)
        note, cakes = _describe_image(classification)
        messages = _add_note_to_last_message(messages, note)

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        message = _ask_groq(conversation)
        if not message.tool_calls:
            return message.content or "", cakes, classification
        if round_number == MAX_TOOL_ROUNDS:
            break

        conversation.append(_assistant_tool_message(message))
        for tool_call in message.tool_calls:
            try:
                cakes = _run_recommend(tool_call.function.arguments)
                result = _cakes_for_llm(cakes)
            except InvalidInputError as error:
                # Dikirim balik ke LLM agar ia bisa memperbaiki panggilannya sendiri.
                result = f"Error: {error}"
            conversation.append({"role": "tool", "tool_call_id": tool_call.id, "content": result})

    raise ChatError(f"Bot memanggil tool lebih dari {MAX_TOOL_ROUNDS} kali")


def _describe_image(classification: dict) -> tuple[str, list[dict]]:
    """Catatan hasil klasifikasi gambar untuk LLM, dan contoh desain untuk ditampilkan."""
    if not classification["recognized"]:
        note = f"[Info gambar] Gambar tidak dikenali sebagai kue Creemy. Jenis kue yang tersedia: {', '.join(LABELS)}"
        return note, []

    label = classification["label"]
    confidence = classification["confidence"]
    info = cake_class_info(label)
    variants = json.dumps(info["varian"], ensure_ascii=False)
    note = f"[Info gambar] Gambar terdeteksi sebagai '{label}' (yakin {confidence:.0%}). Varian: {variants}"
    return note, info["contoh"]


def _add_note_to_last_message(messages: list[dict], note: str) -> list[dict]:
    # Salinan baru: list milik pemanggil tidak diubah.
    last = messages[-1]
    text = last["content"].strip() or DEFAULT_IMAGE_QUESTION
    return [*messages[:-1], {**last, "content": f"{text}\n\n{note}"}]


def _ask_groq(conversation: list[dict]):
    try:
        response = _client.chat.completions.create(model=MODEL, messages=conversation, tools=[RECOMMEND_TOOL])
    except GroqError as error:
        raise ChatError("Gagal menghubungi Groq") from error
    return response.choices[0].message


def _assistant_tool_message(message) -> dict:
    """Pesan assistant berisi tool-call, untuk disimpan di riwayat sebelum hasil tool."""
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
            }
            for tool_call in message.tool_calls
        ],
    }


def _run_recommend(arguments_json: str) -> list[dict]:
    # Argumen datang dari LLM: ambil hanya yang kita kenal, jangan **arguments.
    arguments = json.loads(arguments_json)
    return recommend(
        query=arguments.get("query", ""),
        label=arguments.get("label"),
        budget=arguments.get("budget"),
        budget_strict=arguments.get("budget_strict", False),
        people=arguments.get("people"),
        top_k=TOP_K,
    )


def _cakes_for_llm(cakes: list[dict]) -> str:
    # "gambar" dibuang: LLM tidak perlu menulis link, gambar ditampilkan frontend lewat "cakes".
    without_image = [{key: value for key, value in cake.items() if key != "gambar"} for cake in cakes]
    return json.dumps(without_image, ensure_ascii=False)
