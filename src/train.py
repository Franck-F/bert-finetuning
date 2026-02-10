import torch
from transformers import BertForSequenceClassification, AdamW, get_scheduler
from tqdm.auto import tqdm
from data_processing import get_dataloaders
import os

def train():
    # Parameters
    model_name = "bert-base-uncased"
    batch_size = 16
    lr = 5e-5
    num_epochs = 3
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    # Load data
    train_dataloader, eval_dataloader, tokenizer = get_dataloaders(model_name, batch_size=batch_size)

    # Load model
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    # Optimizer and Scheduler
    optimizer = AdamW(model.parameters(), lr=lr)
    num_training_steps = num_epochs * len(train_dataloader)
    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )

    # Training loop
    progress_bar = tqdm(range(num_training_steps))

    model.train()
    for epoch in range(num_epochs):
        for batch in train_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)
            
        print(f"Epoch {epoch+1} completed. Loss: {loss.item()}")

    # Save the model
    save_path = "./models/bert-sentiment-classifier"
    os.makedirs(save_path, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train()
