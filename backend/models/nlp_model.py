from transformers import pipeline

print("Loading NLP Model...")
nlp_pipeline = pipeline("sentiment-analysis")
print("NLP Model loaded!")

def analyze_text(text: str):
    result = nlp_pipeline(text)
    return result[0]  # {'label': 'POSITIVE', 'score': 0.9998}
