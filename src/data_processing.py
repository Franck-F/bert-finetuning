import torch
from datasets import load_dataset
from transformers import BertTokenizer
from torch.utils.data import DataLoader

def get_dataloaders(model_name='bert-base-uncased', batch_size=16, max_length=128):
    """
    Loads the IMDb dataset, tokenizes it, and returns DataLoaders for training and testing.
    """
    print("Loading IMDb dataset...")
    dataset = load_dataset("imdb")
    
    tokenizer = BertTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=max_length)

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # Remove the text column because the model does not accept raw text as input
    tokenized_datasets = tokenized_datasets.remove_columns(["text"])
    # Rename the label column to labels because the model expects the argument to be named labels
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    # Set the format to torch tensors
    tokenized_datasets.set_format("torch")

    # Subset for faster training if needed (optional)
    # train_dataset = tokenized_datasets["train"].shuffle(seed=42).select(range(1000))
    # test_dataset = tokenized_datasets["test"].shuffle(seed=42).select(range(500))
    
    train_dataset = tokenized_datasets["train"]
    test_dataset = tokenized_datasets["test"]

    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)
    eval_dataloader = DataLoader(test_dataset, batch_size=batch_size)

    return train_dataloader, eval_dataloader, tokenizer

if __name__ == "__main__":
    train_loader, test_loader, tokenizer = get_dataloaders(batch_size=8)
    for batch in train_loader:
        print({k: v.shape for k, v in batch.items()})
        break
