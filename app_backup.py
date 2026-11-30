
from flask import Flask, render_template, request
import joblib
import re
import numpy as np

app = Flask(__name__)

# =====================================
# LOAD TRAINED ML MODEL
# =====================================

model = joblib.load("models/linear_svm.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# =====================================
# TEXT CLEANING
# =====================================

def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =====================================
# JOB ANALYSIS
# =====================================

def analyze_job(title, company_profile, description,
                requirements, benefits):

    combined_text = (
        title + " " +
        company_profile + " " +
        description + " " +
        requirements + " " +
        benefits
    )

    cleaned_text = clean_text(combined_text)

    # Convert text into TF-IDF features
    features = vectorizer.transform([cleaned_text])

    # Generate prediction
    prediction = int(model.predict(features)[0])

    # SVM decision score
    decision_score = float(
        model.decision_function(features)[0]
    )

    if prediction == 1:
        result = "Potentially Fraudulent"
        status = "fraud"
        explanation = "The model identified patterns associated with fraudulent job postings."
    else:
        result = "Likely Legitimate"
        status = "legitimate"
        explanation = "The model identified patterns associated with legitimate job postings."

    # Explain influential text features
    feature_names = vectorizer.get_feature_names_out()

    contributions = (
        features.toarray().ravel() * model.coef_[0]
    )

    if prediction == 1:
        indices = np.argsort(contributions)[::-1]
    else:
        indices = np.argsort(contributions)

    influential_terms = []

    for index in indices:
        if contributions[index] == 0:
            continue

        influential_terms.append({
            "word": feature_names[index],
            "impact": round(float(contributions[index]), 4)
        })

        if len(influential_terms) == 6:
            break

    return {
        "result": result,
        "status": status,
        "explanation": explanation,
        "decision_score": round(decision_score, 4),
        "influential_terms": influential_terms
    }


# =====================================
# HOME PAGE
# =====================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        title = request.form.get("title", "").strip()
        company_profile = request.form.get("company_profile", "").strip()
        description = request.form.get("description", "").strip()
        requirements = request.form.get("requirements", "").strip()
        benefits = request.form.get("benefits", "").strip()

        if not title or not description:
            error = "Please enter at least a job title and job description."

        else:
            result = analyze_job(
                title,
                company_profile,
                description,
                requirements,
                benefits
            )

    return render_template(
        "index.html",
        result=result,
        error=error
    )


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(debug=True, port=5000)
