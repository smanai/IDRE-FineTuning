import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def infer_llm(
    model_dir: str,
    system_prompt: str,
    user_input: str,
    max_new_tokens: int = 128,
    top_p: float = 0.9,
    temperature: float = 0.6,
    device: str = None
) -> str:
    """
    Run inference with a fine-tuned LLaMA model.

    Args:
        model_dir (str): Path or HuggingFace repo of the fine-tuned model.
        system_prompt (str): System prompt for the model.
        user_input (str): User input to be reformulated.
        max_new_tokens (int): Maximum number of tokens to generate.
        top_p (float): Top-p sampling parameter.
        temperature (float): Sampling temperature.
        device (str): Device to run inference on ("cuda", "cpu", or None for auto).

    Returns:
        str: Model's generated output.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    for k, v in inputs.items():
        inputs[k] = v.to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id
        )
    result = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    # Extract only the assistant's answer if present
    parts = result.split("assistant\n\n")
    return parts[1] if len(parts) > 1 else result

# Example usage:
# output = infer_llm("llamantino_FT_model", sys, "Hai un'infezione del sangue grave che richiede un trattamento urgente.")
# print(output)