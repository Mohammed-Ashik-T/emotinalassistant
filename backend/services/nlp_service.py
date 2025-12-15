from transformers import pipeline

print("Loading NLP Model...")
nlp = pipeline("sentiment-analysis")  # default: distilbert

def analyze_text(text):
    result = nlp(text)[0]
    return result  # {'label': 'POSITIVE', 'score': 0.99}
