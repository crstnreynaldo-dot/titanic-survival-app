import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 1. Page Configuration
st.set_page_config(
    page_title="Titanic Survival App",
    page_icon="🚢",
    layout="wide"
)

st.title("Titanic Survival Prediction")
st.write("Explore Titanic passenger data and predict passenger survival.")

# 2. Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

dataset = load_data()

# 3. Load Trained Model
@st.cache_resource
def load_model():
    return joblib.load("models/titanic.joblib")

model_data = load_model()
model = model_data["model"]
model_columns = model_data["columns"]

# 4. Dashboard Metrics
total_passengers = len(dataset)
survival_rate = dataset["Survived"].mean() * 100
missing_values = dataset.isnull().sum().sum()

st.subheader("Titanic Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Passengers", total_passengers)
col2.metric("Survival Rate", f"{survival_rate:.2f}%")
col3.metric("Missing Values", missing_values)

# 5. Tabs
tab1, tab2 = st.tabs(["Exploratory Data Analysis", "Survival Prediction"])

# ini untuk EDA(req soal)

with tab1:

    st.subheader("Passenger Dataset")
    st.write("Overview of the Titanic passenger dataset.")

    display_dataset = dataset.copy()

    display_dataset["Survived"] = display_dataset["Survived"].map({
    1: "Survived",
    0: "Not Survived"
    })

    st.dataframe(display_dataset)


    st.subheader("Data Analysis")

    chart1, chart2 = st.tabs([
        "Survival by Gender",
        "Survival by Passenger Class"
    ])

    # Chart 1: Survival by Gender
    with chart1:

        survival_gender = dataset.groupby(
            "Sex"
        )["Survived"].mean() * 100

        st.write("WHY: To understand whether gender is related to passenger survival.")

        fig, ax = plt.subplots()

        survival_gender.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Survival Rate by Gender")
        ax.set_xlabel("Gender")
        ax.set_ylabel("Survival Rate (%)")
        ax.set_ylim(0, 100)

        st.pyplot(fig)
        plt.close(fig)

        st.write("WHAT: This chart shows the percentage of male and female passengers who survived.")

        st.write("SO WHAT: The chart helps identify differences in survival rates between genders.")

    # Chart 2: Survival by Passenger Class
    with chart2:

        survival_class = dataset.groupby(
            "Pclass"
        )["Survived"].mean() * 100

        st.write("WHY: To understand the relationship between passenger class and survival.")

        fig, ax = plt.subplots()

        survival_class.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Survival Rate by Passenger Class")
        ax.set_xlabel("Passenger Class")
        ax.set_ylabel("Survival Rate (%)")
        ax.set_ylim(0, 100)

        st.pyplot(fig)
        plt.close(fig)

        st.write("WHAT: This chart displays the survival percentage for first, second, and third-class passengers.")

        st.write("SO WHAT: The chart helps identify whether passenger class was associated with survival.")

# bagian memprediksi 

with tab2:

    st.subheader("Predict Passenger Survival")

    st.write("Enter passenger information to predict the survival result.")

    with st.form("prediction_form"):

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3])

        sex = st.selectbox(
            "Gender",
            ["male", "female"])

        age = st.number_input(
            "Age (years)",
            min_value=0.0,
            max_value=100.0,
            value=25.0)

        sibsp = st.number_input(
            "Number of Siblings/Spouses Aboard",
            min_value=0,
            max_value=10,
            value=0)

        parch = st.number_input(
            "Number of Parents/Children Aboard",
            min_value=0,
            max_value=10,
            value=0)

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            value=30.0)

        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"],
            format_func=lambda x: {
                "S": "Southampton",
                "C": "Cherbourg",
                "Q": "Queenstown"
            }[x])

        submitted = st.form_submit_button("Predict Survival")

    if submitted:

        input_data = pd.DataFrame({
            "Pclass": [pclass],
            "Sex": [sex],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare],
            "Embarked": [embarked]
        })

        # Encode categorical data
        input_data = pd.get_dummies(
            input_data,
            columns=["Sex", "Embarked"],
            dtype=int
        )

        # Match training columns
        input_data = input_data.reindex(
            columns=model_columns,
            fill_value=0
        )

        # Make prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.success("Survived!")
        else:
            st.error("Did not survive.")

        st.write(
            f"Chance of survival: {probability:.2%}"
        )

        st.progress(float(probability))
