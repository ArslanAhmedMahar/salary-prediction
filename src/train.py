import joblib
from sklearn.linear_model import LinearRegression

from data_preprocessing import load_data, clean_data, split_data, encode_and_scale
from evaluate import evaluate_model

DATA_PATH = "data/salary_data.csv"
MODELS_DIR = "models"


def main():
    df = load_data(DATA_PATH)
    df_clean = clean_data(df)

    X_train, X_test, y_train, y_test = split_data(df_clean)
    X_train_final, X_test_final, artifacts = encode_and_scale(X_train, X_test, y_train)

    model = LinearRegression()
    model.fit(X_train_final, y_train)

    y_pred = model.predict(X_test_final)
    metrics = evaluate_model(y_test, y_pred)
    print(f"MAE:  {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"R2:   {metrics['r2']:.4f}")

    joblib.dump(model, f"{MODELS_DIR}/salary_model.pkl")
    joblib.dump(artifacts["gender_encoder"], f"{MODELS_DIR}/gender_encoder.pkl")
    joblib.dump(artifacts["education_encoder"], f"{MODELS_DIR}/education_encoder.pkl")
    joblib.dump(artifacts["job_title_means"], f"{MODELS_DIR}/job_title_means.pkl")
    joblib.dump(artifacts["global_mean_salary"], f"{MODELS_DIR}/global_mean_salary.pkl")
    joblib.dump(artifacts["scaler"], f"{MODELS_DIR}/scaler.pkl")

    print("Model and preprocessing artifacts saved to models/")


if __name__ == "__main__":
    main()
