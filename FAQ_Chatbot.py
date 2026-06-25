import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# FAQ Questions & Answers
faq_data = {
    "What is AI?": "AI stands for Artificial Intelligence.",
    "What is Machine Learning?": "Machine Learning is a subset of AI.",
    "What is Python?": "Python is a popular programming language.",
    "What is NLP?": "NLP stands for Natural Language Processing.",
    "What is Deep Learning?": "Deep Learning is a subset of Machine Learning."
}

# Preprocess Text
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

questions = list(faq_data.keys())
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

print("FAQ Chatbot Started!")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    processed_input = preprocess(user_input)

    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, question_vectors)

    best_match_index = similarity.argmax()

    if similarity[0][best_match_index] > 0.2:
        print("Bot:", faq_data[questions[best_match_index]])
    else:
        print("Bot: Sorry, I don't know the answer.")
