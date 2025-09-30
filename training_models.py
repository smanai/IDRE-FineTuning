import os
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import pandas as pd
from transformers import Trainer, TrainerCallback

def finetune_llm(
    base_model: str,
    train_csv_path: str,
    output_dir: str = "llama_finetuned",
    access_token: str = None,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 16,
    learning_rate: float = 1e-5,
    max_length: int = 512,
    template: str = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
riscrivi la frase in lingua italiana aumentando il contenuto empatico <|eot_id|> <|start_header_id|>user<|end_header_id|>
{} <|eot_id|> <|start_header_id|>assistant<|end_header_id|>
{} <|eot_id|> <|end_of_text|>
"""
):
    """
    Fine-tune a LLaMA-based model using LoRA on a custom dataset.

    Args:
        base_model (str): HuggingFace model name or path.
        train_csv_path (str): Path to the training CSV file (must have 'original' and 'rephrased' columns).
        output_dir (str): Directory to save the fine-tuned model.
        access_token (str): HuggingFace access token.
        lora_r (int): LoRA rank.
        lora_alpha (int): LoRA alpha.
        lora_dropout (float): LoRA dropout.
        num_train_epochs (int): Number of training epochs.
        per_device_train_batch_size (int): Batch size per device.
        learning_rate (float): Learning rate.
        max_length (int): Max token length for truncation.
        template (str): Prompt template for formatting data.
    """
    if access_token:
        os.environ["HUGGINGFACE_TOKEN"] = access_token

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map="auto",
        use_auth_token=access_token,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_auth_token=access_token)

    # LoRA config
    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"],
        bias="none",
        lora_dropout=lora_dropout,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)

    # Prepare dataset
    df_train = pd.read_csv(train_csv_path, sep="\t")
    df_train['mapped'] = df_train.apply(lambda row: template.format(row['original'], row['rephrased']), axis=1)
    dataset = Dataset.from_pandas(df_train[['mapped']])

    # Tokenization
    def preprocess_data(example):
        return tokenizer(
            example["mapped"],
            truncation=True,
            max_length=max_length,
        )
    tokenized_dataset = dataset.map(preprocess_data, batched=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        learning_rate=learning_rate,
        optim="adamw_torch",
        logging_dir=os.path.join(output_dir, 'logs'),
        logging_steps=10,
        save_strategy="epoch",
    )

    # Optional: Custom logging callback
    class CustomLoggingCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            essential_logs = {key: logs[key] for key in ['loss', 'learning_rate', 'epoch'] if key in logs}
            if essential_logs:
                print(essential_logs)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        callbacks=[CustomLoggingCallback],
    )

    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model and tokenizer saved to {output_dir}")