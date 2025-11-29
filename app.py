from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open('fake_news_model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    news_text = request.form['news']
    vector = tfidf.transform([news_text])
    prediction = model.predict(vector)[0]
    result = "Real News ✅" if prediction == 1 else "Fake News ❌"
    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)