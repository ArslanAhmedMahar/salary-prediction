import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

EDUCATION_ORDER = [["High School", "Bachelor's", "Master's", "PhD"]]
NUMERIC_COLS = ["Age", "Years of Experience", "Job Title Encoded", "Education Level Encoded"]


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    df = df.drop_duplicates()
    df = df.dropna()
    df = df[df["Salary"] >= 10000]

    df = df.copy()
    df["Education Level"] = df["Education Level"].replace({
        "Bachelor's Degree": "Bachelor's",
        "Master's Degree": "Master's",
        "phD": "PhD",
    })

    df = df[~(df["Age"] - df["Years of Experience"] < 18)]
    return df


def split_data(df, test_size=0.2, random_state=42):
    X = df.drop(columns=["Salary"])
    y = df["Salary"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def encode_and_scale(X_train, X_test, y_train):
    X_train = X_train.copy()
    X_test = X_test.copy()

    gender_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first")
    gender_train_encoded = gender_encoder.fit_transform(X_train[["Gender"]])
    gender_test_encoded = gender_encoder.transform(X_test[["Gender"]])

    education_encoder = OrdinalEncoder(categories=EDUCATION_ORDER)
    edu_train_encoded = education_encoder.fit_transform(X_train[["Education Level"]])
    edu_test_encoded = education_encoder.transform(X_test[["Education Level"]])

    train_temp = X_train.copy()
    train_temp["Salary"] = y_train
    job_title_means = train_temp.groupby("Job Title")["Salary"].mean()
    global_mean_salary = y_train.mean()

    X_train["Job Title Encoded"] = X_train["Job Title"].map(job_title_means)
    X_test["Job Title Encoded"] = X_test["Job Title"].map(job_title_means).fillna(global_mean_salary)

    gender_train_df = pd.DataFrame(gender_train_encoded, columns=gender_encoder.get_feature_names_out(), index=X_train.index)
    gender_test_df = pd.DataFrame(gender_test_encoded, columns=gender_encoder.get_feature_names_out(), index=X_test.index)

    edu_train_df = pd.DataFrame(edu_train_encoded, columns=["Education Level Encoded"], index=X_train.index)
    edu_test_df = pd.DataFrame(edu_test_encoded, columns=["Education Level Encoded"], index=X_test.index)

    X_train_final = pd.concat([X_train[["Age", "Years of Experience", "Job Title Encoded"]], edu_train_df, gender_train_df], axis=1)
    X_test_final = pd.concat([X_test[["Age", "Years of Experience", "Job Title Encoded"]], edu_test_df, gender_test_df], axis=1)

    scaler = StandardScaler()
    X_train_final[NUMERIC_COLS] = scaler.fit_transform(X_train_final[NUMERIC_COLS])
    X_test_final[NUMERIC_COLS] = scaler.transform(X_test_final[NUMERIC_COLS])

    artifacts = {
        "gender_encoder": gender_encoder,
        "education_encoder": education_encoder,
        "job_title_means": job_title_means,
        "global_mean_salary": global_mean_salary,
        "scaler": scaler,
    }

    return X_train_final, X_test_final, artifacts
