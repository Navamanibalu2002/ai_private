from flask import Flask, request, jsonify
from flask_cors import CORS
from rag_agent import RAGAgent

app = Flask(__name__)
CORS(app)
agent = RAGAgent()

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '')
    response = agent.chat(user_message)
    return jsonify({'response': response})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
