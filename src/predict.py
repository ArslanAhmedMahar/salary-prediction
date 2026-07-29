import joblib
import pandas as pd

model = joblib.load("models/salary_model.pkl")
gender_encoder = joblib.load("models/gender_encoder.pkl")
education_encoder = joblib.load("models/education_encoder.pkl")
job_title_means = joblib.load("models/job_title_means.pkl")
global_mean_salary = joblib.load("models/global_mean_salary.pkl")
scaler = joblib.load("models/scaler.pkl")


def preprocess(raw_input):
    df = pd.DataFrame([raw_input])

    gender_encoded = gender_encoder.transform(df[["Gender"]])
    gender_df = pd.DataFrame(gender_encoded, columns=gender_encoder.get_feature_names_out())

    education_encoded = education_encoder.transform(df[["Education Level"]])
    education_df = pd.DataFrame(education_encoded, columns=["Education Level Encoded"])

    df["Job Title Encoded"] = df["Job Title"].map(job_title_means)
    df["Job Title Encoded"] = df["Job Title Encoded"].fillna(global_mean_salary)

    final_df = pd.concat([df[["Age", "Years of Experience", "Job Title Encoded"]], education_df, gender_df], axis=1)

    numeric_cols = ["Age", "Years of Experience", "Job Title Encoded", "Education Level Encoded"]
    final_df[numeric_cols] = scaler.transform(final_df[numeric_cols])

    return final_df


def predict_salary(raw_input):
    processed = preprocess(raw_input)
    prediction = model.predict(processed)
    return prediction[0]


if __name__ == "__main__":
    sample_input = {
        "Age": 30,
        "Gender": "Male",
        "Education Level": "Bachelor's",
        "Job Title": "Data Scientist",
        "Years of Experience": 5
    }

    predicted_salary = predict_salary(sample_input)
    print(f"Predicted Salary: ${predicted_salary:,.2f}")
