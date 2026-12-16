"""Expected token ids for tricky strings, produced by llama.cpp's llama-tokenize
(CPU build). Writes golden/tokenizer_cases.txt: one case per line,
"<hex of UTF-8 text>\\t<comma-separated ids>". The engine test
(tests/test_tokenizer.cpp) must reproduce them exactly.

Usage: python gen_tokenizer_tests.py PATH/TO/llama-tokenize.exe MODEL.gguf
"""
import os
import subprocess
import sys
import tempfile

CASES = [
    "Hello world",
    "The capital of France is",
    "I'm sure they'll say it's fine, we've done THAT'S IT'D",
    "今天天气很好，我们去公园放风筝。",
    "混合专家模型（MoE）把网络拆成许多专家子网络。",
    "日本語のテキストとカタカナ、ひらがな。한국어도 있어요.",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n",
    "Numbers: 1234567 3.14159 -42 1e10 2026-12-16",
    "Spaces   and\ttabs\t\tand\n\nnewlines\r\n\r\n  end  ",
    "   leading and trailing   ",
    "emoji 😀🎉👍🏽 and symbols ©®™ → ← ∑ ∫",
    "naïve café résumé coöperate é (combining accent)",
    "Ünïcödé ÀÉÎÕÜ ßẞ ﬁ ﬂ",
    "<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>",
    "x = {\"key\": [1, 2, 3], 'b': None}  # comment",
    "!!!??? ... --- *** ### @@@",
    "\n\n\n",
    " ",
    "a",
    "مرحبا بالعالم",
    "Привет, мир! Как дела?",
    "हिन्दी पाठ",
]


def main():
    tok_exe, model = sys.argv[1], sys.argv[2]
    lines = []
    for text in CASES:
        with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".txt") as f:
            f.write(text.encode("utf-8"))
            path = f.name
        r = subprocess.run([tok_exe, "-m", model, "-f", path, "--ids", "--log-disable"],
                           capture_output=True, text=True)
        os.unlink(path)
        out = [l for l in r.stdout.strip().splitlines() if l.startswith("[")][-1]
        ids = [int(t) for t in out.strip("[]").split(",") if t.strip()]
        lines.append(text.encode("utf-8").hex() + "\t" + ",".join(map(str, ids)))
        print(repr(text[:40]), "->", len(ids), "tokens")
    dst = os.path.join(os.path.dirname(__file__), "golden", "tokenizer_cases.txt")
    with open(dst, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", dst)


if __name__ == "__main__":
    main()
