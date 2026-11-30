import joblib

model = joblib.load(
    "models/experiments/tuned_svm_pipeline.pkl"
)

print("Pipeline loaded successfully!")

print("\nPipeline structure:")
print(model)

print("\nPipeline steps:")
print(model.named_steps)

print("\nTesting prediction:")

sample = [
    "Urgent hiring! Work from home. "
    "Pay registration fee to get the job."
]

prediction = model.predict(sample)

print("Prediction:", prediction[0])
print("Result:", "Fraudulent" if prediction[0] == 1 else "Legitimate")