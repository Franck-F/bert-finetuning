import torch
from transformers import BertForSequenceClassification, BertTokenizer
import evaluate
from data_processing import get_dataloaders
from tqdm.auto import tqdm

def evaluate_model():
    model_path = "./models/bert-sentiment-classifier"
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    print(f"Loading model from {model_path}...")
    model = BertForSequenceClassification.from_pretrained(model_path)
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model.to(device)
    
    _, eval_dataloader, _ = get_dataloaders(batch_size=16)
    
    metric = evaluate.load("accuracy")
    model.eval()
    
    print("Evaluating...")
    for batch in tqdm(eval_dataloader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)
        
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        metric.add_batch(predictions=predictions, references=batch["labels"])
    
    final_score = metric.compute()
    print(f"Final Accuracy: {final_score['accuracy']}")
    return final_score

def predict(text):
    model_path = "./models/bert-sentiment-classifier"
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    model = BertForSequenceClassification.from_pretrained(model_path)
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    
    prediction = torch.argmax(logits, dim=-1).item()
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"Text: {text}\nSentiment: {sentiment}")
    return sentiment

if __name__ == "__main__":
    # Test prediction
    predict("This movie was absolutely fantastic! I loved every minute of it.")
    predict("It was a waste of time. The acting was terrible.")
