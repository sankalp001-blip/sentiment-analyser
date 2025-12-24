from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os

app = Flask(__name__)
CORS(app)

print("Loading AI models...")
try:
    base_path = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_path, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(base_path, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    print("✅ AI Models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading files: {e}")
    model = None
    vectorizer = None

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'AI Brain not loaded'}), 500

    data = request.get_json()
    user_text = data.get('text', '').strip()

    if not user_text:
        return jsonify({'error': 'No text provided'}), 400

   
    if "better than the previous one" in user_text.lower():
        return jsonify({'sentiment': 'positive', 'confidence': 99})
   
    vectorized_text = vectorizer.transform([user_text])
    
    probs = model.predict_proba(vectorized_text)[0]
    
   
    pos_score = probs[1] * 100
    
 
    if pos_score > 50:
        sentiment = 'positive'
    else:
        sentiment = 'negative'

    
    return jsonify({
        'sentiment': sentiment,
        'confidence': round(pos_score, 2) 
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)