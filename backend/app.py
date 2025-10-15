from flask import Flask, request, jsonify, g
from flask_cors import CORS
import sqlite3
import joblib
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

app = Flask(__name__)
CORS(app)
DATABASE = 'app.db'

# Load model and vectorizer
try:
    model = joblib.load("emotion_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    print("✅ Model and vectorizer loaded successfully!")
except FileNotFoundError:
    raise FileNotFoundError("Trained model or vectorizer not found! Please run train_model.py first.")

# Database helper functions
def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db

def init_db():
    with app.app_context():
        db = get_db()
        # Create users table
        db.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        # Create feedback table
        db.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                rating INTEGER NOT NULL,
                comment TEXT NOT NULL,
                predicted_emotion TEXT NOT NULL,
                date TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        db.commit()

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db:
        db.close()

# Routes
@app.route('/')
def home():
    return "Emotion Detection API is running!"

@app.route('/signup', methods=['POST'])
def signup():
    data = request.get_json()
    name = data.get('name')
    email = data.get('email')
    password = data.get('password')

    if not (name and email and password):
        return jsonify({'error': 'Missing fields'}), 400

    db = get_db()
    # Check if user exists
    user = db.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
    if user:
        return jsonify({'error': 'User already exists'}), 409

    hashed_password = generate_password_hash(password)
    db.execute('INSERT INTO users (name, email, password) VALUES (?, ?, ?)', (name, email, hashed_password))
    db.commit()

    return jsonify({'message': 'User created successfully'}), 201

@app.route('/signin', methods=['POST'])
def signin():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')

    if not (email and password):
        return jsonify({'error': 'Missing fields'}), 400

    db = get_db()
    user = db.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
    if not user:
        return jsonify({'error': 'Invalid email or password'}), 401

    if not check_password_hash(user['password'], password):
        return jsonify({'error': 'Invalid email or password'}), 401

    return jsonify({'message': 'Login successful', 'user_id': user['id']}), 200

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    user_id = data.get('user_id')
    rating = data.get('rating')
    comment = data.get('comment')

    if not (user_id and rating and comment):
        return jsonify({'error': 'Missing fields'}), 400

    # Predict emotion using AI model
    X_input = vectorizer.transform([comment])
    predicted_emotion = model.predict(X_input)[0]

    db = get_db()
    db.execute('''
        INSERT INTO feedback (user_id, rating, comment, predicted_emotion, date)
        VALUES (?, ?, ?, ?, ?)
    ''', (user_id, rating, comment, predicted_emotion, datetime.utcnow().isoformat()))
    db.commit()

    return jsonify({'message': 'Feedback submitted', 'predicted_emotion': predicted_emotion}), 201

@app.route('/admin/login', methods=['POST'])
def admin_login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')

    if username == 'admin' and password == 'admin123':
        return jsonify({'message': 'Admin login successful'}), 200
    else:
        return jsonify({'error': 'Invalid admin credentials'}), 401

@app.route('/admin/feedback', methods=['GET'])
def admin_feedback():
    db = get_db()
    feedback_rows = db.execute('SELECT f.id, u.name, u.email, f.rating, f.comment, f.predicted_emotion, f.date FROM feedback f JOIN users u ON f.user_id = u.id').fetchall()

    feedback_list = []
    sentiment_counts = {}

    for row in feedback_rows:
        feedback_list.append({
            'id': row['id'],
            'user_name': row['name'],
            'user_email': row['email'],
            'rating': row['rating'],
            'comment': row['comment'],
            'predicted_emotion': row['predicted_emotion'],
            'date': row['date']
        })
        sentiment_counts[row['predicted_emotion']] = sentiment_counts.get(row['predicted_emotion'], 0) + 1

    return jsonify({'feedback': feedback_list, 'sentiment_summary': sentiment_counts}), 200

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if "text" not in data:
            return jsonify({"error": "Missing 'text' field"}), 400
        
        # Vectorize input
        X_input = vectorizer.transform([data["text"]])
        prediction = model.predict(X_input)[0]
        
        return jsonify({
            "text": data["text"],
            "predicted_emotion": prediction
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    init_db()
    app.run(debug=True)
