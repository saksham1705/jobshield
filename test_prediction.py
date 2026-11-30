
import joblib
import re

# Load trained model and TF-IDF vectorizer
model = joblib.load("models/linear_svm.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def predict_job(title, company_profile, description,
                requirements, benefits):

    combined_text = (
        str(title) + " " +
        str(company_profile) + " " +
        str(description) + " " +
        str(requirements) + " " +
        str(benefits)
    )

    cleaned_text = clean_text(combined_text)

    # Convert text into TF-IDF features
    features = vectorizer.transform([cleaned_text])

    # Predict using Linear SVM
    prediction = model.predict(features)[0]

    decision_score = model.decision_function(features)[0]

    if prediction == 1:
        result = "POTENTIALLY FRAUDULENT"
    else:
        result = "LIKELY LEGITIMATE"

    print("\n" + "=" * 45)
    print("           JOBSHIELD RESULT")
    print("=" * 45)

    print("Job Title:", title)
    print("Prediction:", result)
    print("SVM Decision Score:", round(float(decision_score), 4))

    print("=" * 45)


# Test advertisement
predict_job(
    title="Work From Home Data Entry Executive",

    company_profile="",

    description="""
    Easy work from home opportunity.
    No experience required.
    Earn attractive monthly income.
    Registration fee required before joining.
    """,

    requirements="Basic computer knowledge.",

    benefits="Flexible working hours."
)

print("\nPrediction engine working successfully!")
