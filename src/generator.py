"""Generator: write an answer with Qwen, using the sources we found."""
from typing import Any

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_TOKENS = 3000
MAX_NEW_TOKENS = 256
SYSTEM_PROMPT = (
    "You answer questions about the vLLM codebase. "
    "Use ONLY the information in the context. "
    "If the answer is not in the context, say that you could not find it. "
    "Be short and precise."
)


class Generator:
    """Loads the language model once, then answers questions."""

    def __init__(self) -> None:
        """Load the tokenizer and the model on the CPU."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer: Any = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, dtype=torch.float32)

    def build_prompt(self, question: str, texts: list[str]) -> str:
        """Put the instructions, the sources and the question together."""
        context = "\n\n".join(texts)
        tokens = self.tokenizer.encode(context)[:MAX_CONTEXT_TOKENS]
        context = self.tokenizer.decode(tokens)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        return str(self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False))

    def answer(self, question: str, texts: list[str]) -> str:
        """Write an answer to the question, based on the texts."""
        prompt = self.build_prompt(question, texts)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        output = self.model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        prompt_size = inputs["input_ids"].shape[1]
        new_tokens = output[0][prompt_size:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return str(text).strip()
