import re
import string
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|https\S+",'', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '' , text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

def get_risk_level(prediction, confidence):
        if prediction == 0:
            if confidence >= 0.7:
                return "safe" , "green"
            else: 
                return "Suspicious" , "yellow"
        else:
            if confidence >= 0.7:
                return "Phishing", "red"
            else:
                return "Suspicious" , "yellow"