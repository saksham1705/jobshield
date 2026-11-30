
from flask import Flask, render_template, request
import joblib
import re
import numpy as np
import os

from database import (
    initialize_database,
    save_analysis,
    get_all_analyses
)


app = Flask(__name__)


# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "experiments",
    "tuned_svm_pipeline.pkl"
)


# =====================================
# 2. INITIALIZE DATABASE
# =====================================

initialize_database()


# =====================================
# 3. LOAD OPTIMISED ML PIPELINE
# =====================================

try:
    model = joblib.load(MODEL_PATH)

    print("=" * 45)
    print("JOBSHIELD OPTIMISED SVM MODEL LOADED")
    print("=" * 45)

except Exception as e:
    raise RuntimeError(
        f"Unable to load JobShield model from: {MODEL_PATH}"
    ) from e


# =====================================
# 4. TEXT CLEANING
# =====================================

def clean_text(text):

    text = str(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =====================================
# 5. JOB ANALYSIS
# =====================================

def analyze_job(
    title,
    company_profile,
    description,
    requirements,
    benefits
):

    # Combine all job posting fields
    combined_text = " ".join([
        title,
        company_profile,
        description,
        requirements,
        benefits
    ])

    cleaned_text = clean_text(combined_text)

    if not cleaned_text:
        raise ValueError("The job posting contains no text.")

    # Generate prediction using the existing threshold
    prediction = int(model.predict([cleaned_text])[0])

    # Calculate SVM decision score
    decision_score = float(
        model.decision_function([cleaned_text])[0]
    )

    # Determine prediction result
    if prediction == 1:

        result = "Potentially Fraudulent"
        status = "fraud"

        explanation = (
            "The model identified patterns associated "
            "with potentially fraudulent job postings."
        )

    else:

        result = "Likely Legitimate"
        status = "legitimate"

        explanation = (
            "The model identified patterns associated "
            "with legitimate job postings."
        )

    # ---------------------------------
    # Extract influential text features
    # ---------------------------------

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["svm"]

    features = vectorizer.transform([cleaned_text])

    feature_names = vectorizer.get_feature_names_out()

    contributions = (
        features.multiply(classifier.coef_[0]).toarray().ravel()
    )

    # Select features supporting the predicted class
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
            "impact": round(
                float(contributions[index]), 4
            )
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
# 6. HOME PAGE
# =====================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        title = request.form.get(
            "title", ""
        ).strip()

        company_profile = request.form.get(
            "company_profile", ""
        ).strip()

        description = request.form.get(
            "description", ""
        ).strip()

        requirements = request.form.get(
            "requirements", ""
        ).strip()

        benefits = request.form.get(
            "benefits", ""
        ).strip()

        # Validate required fields
        if not title or not description:

            error = (
                "Please enter at least a job title "
                "and job description."
            )

        else:

            try:

                # Run machine learning analysis
                result = analyze_job(
                    title,
                    company_profile,
                    description,
                    requirements,
                    benefits
                )

            except Exception:

                app.logger.exception(
                    "Job analysis failed"
                )

                error = (
                    "Unable to complete job analysis. "
                    "Please check your input and try again."
                )

            # Save the result separately
            if result is not None:

                try:

                    save_analysis(
                        title,
                        company_profile,
                        description,
                        requirements,
                        benefits,
                        result["result"],
                        result["decision_score"]
                    )

                    print("\nJob analysis saved successfully!")
                    print("Job Title:", title)
                    print("Prediction:", result["result"])
                    print(
                        "Decision Score:",
                        result["decision_score"]
                    )

                except Exception:

                    app.logger.exception(
                        "Prediction completed, but saving to "
                        "the database failed"
                    )

                    error = (
                        "The prediction was completed, but "
                        "could not be saved to history."
                    )

    return render_template(
        "index.html",
        result=result,
        error=error
    )


# =====================================
# 7. PREDICTION HISTORY
# =====================================

@app.route("/history")
def history():

    try:

        records = get_all_analyses()

        return render_template(
            "history.html",
            records=records
        )

    except Exception:

        app.logger.exception(
            "Unable to retrieve prediction history"
        )

        return render_template(
            "history.html",
            records=[],
            error="Unable to load prediction history."
        )


# =====================================
# 8. RUN APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )
