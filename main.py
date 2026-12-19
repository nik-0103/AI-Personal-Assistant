
from flask import Flask, render_template, request, jsonify
import os
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError

app = Flask(__name__)

# Load environment variables
load_dotenv()

# Get Groq API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Connect to Groq API
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

# Updated Groq model
MODEL = "openai/gpt-oss-120b"


# Home Page
@app.route("/")
def hello_world():
    return render_template("index.html")


# AI Assistant
@app.route("/ask", methods=["POST"])
def ask():

    question = request.form.get("question", "").strip()

    if not question:
        return jsonify({
            "response": "Please enter a question."
        }), 400

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Act like a helpful personal assistant."
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.7,
            max_tokens=512
        )

        answer = response.choices[0].message.content

        return jsonify({
            "response": answer.strip() if answer else "No response generated."
        }), 200

    except RateLimitError:
        return jsonify({
            "response": "Groq API rate limit or quota exceeded. Please check your Groq account."
        }), 429

    except APIError as e:
        return jsonify({
            "response": f"Groq API error: {str(e)}"
        }), 500

    except Exception as e:
        return jsonify({
            "response": f"Unexpected error: {str(e)}"
        }), 500


# Email Summarizer
@app.route("/summarize", methods=["POST"])
def summarize():

    email_text = request.form.get("email", "").strip()

    if not email_text:
        return jsonify({
            "response": "Please enter email text to summarize."
        }), 400

    prompt = (
        "Summarize the following email in 2-3 sentences:\n\n"
        f"{email_text}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Act like an expert email assistant."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=512
        )

        summary = response.choices[0].message.content

        return jsonify({
            "response": summary.strip() if summary else "No summary generated."
        }), 200

    except RateLimitError:
        return jsonify({
            "response": "Groq API rate limit or quota exceeded. Please check your Groq account."
        }), 429

    except APIError as e:
        return jsonify({
            "response": f"Groq API error: {str(e)}"
        }), 500

    except Exception as e:
        return jsonify({
            "response": f"Unexpected error: {str(e)}"
        }), 500


# Run Flask Application
if __name__ == "__main__":
    app.run(debug=True)
