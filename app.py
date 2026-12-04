# Import standard libraries needed for the web app
import os
import joblib
import pandas as pd
import streamlit as st

# Set the browser tab title and page layout
st.set_page_config(
    page_title="Water Quality Prediction System",
    layout="centered"
)

# File name of the saved Machine Learning pipeline created by the notebook
model_path = "best_water_potability_model.joblib"

# Display the main application title and subtitle on the web page
st.title("Water Quality Prediction System")
st.subheader("Machine Learning Based Water Potability Analysis")

st.write(
    "This web application uses our saved Machine Learning model to predict whether "
    "a water sample matches Potable (1) or Non-potable (0) patterns from the dataset."
)

# Step 1: Load the saved Machine Learning model from the project folder
# Check if the model file exists before trying to load it
if not os.path.exists(model_path):
    st.error(
        "The trained model file 'best_water_potability_model.joblib' was not found. "
        "Please run all cells in 'water_quality_analysis.ipynb' first to create it."
    )
    st.stop()

# Load the saved pipeline (which includes the median imputer and trained classifier)
model = joblib.load(model_path)

# Step 2: Quick sample presets using verified records from water_potability.csv
# Users can pick a preset to prefill the boxes or enter their own numbers
st.header("Quick Sample Inputs")

preset_choice = st.selectbox(
    "Choose a preset to prefill values (or keep Training Medians and edit manually):",
    [
        "Training Medians",
        "Non-potable Dataset Example",
        "Potable Dataset Example"
    ]
)

# Set default values based on the user's preset selection using simple if/elif/else
if preset_choice == "Non-potable Dataset Example":
    # Actual complete record from water_potability.csv (row index 3, original label = 0)
    default_values = {
        "ph": 8.32,
        "Hardness": 214.37,
        "Solids": 22018.42,
        "Chloramines": 8.06,
        "Sulfate": 356.89,
        "Conductivity": 363.27,
        "Organic_carbon": 18.44,
        "Trihalomethanes": 100.34,
        "Turbidity": 4.63
    }
    st.info("Loaded a complete Non-potable record (Potability = 0) from water_potability.csv. Note: A Machine Learning model may not always predict every dataset example's original label correctly.")
elif preset_choice == "Potable Dataset Example":
    # Actual complete record from water_potability.csv (row index 250, original label = 1)
    default_values = {
        "ph": 9.45,
        "Hardness": 145.81,
        "Solids": 13168.53,
        "Chloramines": 9.44,
        "Sulfate": 310.58,
        "Conductivity": 592.66,
        "Organic_carbon": 8.61,
        "Trihalomethanes": 77.58,
        "Turbidity": 3.88
    }
    st.info("Loaded a complete Potable record (Potability = 1) from water_potability.csv. Note: A Machine Learning model may not always predict every dataset example's original label correctly.")
else:
    # Default values based on the medians of the 80% training dataset
    default_values = {
        "ph": 7.04,
        "Hardness": 196.93,
        "Solids": 20866.34,
        "Chloramines": 7.12,
        "Sulfate": 333.07,
        "Conductivity": 424.94,
        "Organic_carbon": 14.21,
        "Trihalomethanes": 66.57,
        "Turbidity": 3.97
    }

# Step 3: Create the input form with 9 numerical input fields
# st.form groups all inputs together so the model only runs when the submit button is clicked
st.header("Enter Water Quality Measurements")

with st.form("water_quality_form"):
    # Place inputs into 2 clean columns using basic Streamlit layout
    col1, col2 = st.columns(2)

    with col1:
        # st.number_input creates a numeric input box with a label and starting value
        # Adding preset_choice to the key makes the box update automatically when the preset changes
        ph_value = st.number_input(
            "pH",
            min_value=0.0,
            max_value=14.0,
            value=default_values["ph"],
            step=0.1,
            key="ph_" + preset_choice
        )
        hardness_value = st.number_input(
            "Hardness",
            min_value=0.0,
            value=default_values["Hardness"],
            step=1.0,
            key="hardness_" + preset_choice
        )
        solids_value = st.number_input(
            "Solids",
            min_value=0.0,
            value=default_values["Solids"],
            step=100.0,
            key="solids_" + preset_choice
        )
        chloramines_value = st.number_input(
            "Chloramines",
            min_value=0.0,
            value=default_values["Chloramines"],
            step=0.1,
            key="chloramines_" + preset_choice
        )
        sulfate_value = st.number_input(
            "Sulfate",
            min_value=0.0,
            value=default_values["Sulfate"],
            step=1.0,
            key="sulfate_" + preset_choice
        )

    with col2:
        conductivity_value = st.number_input(
            "Conductivity",
            min_value=0.0,
            value=default_values["Conductivity"],
            step=1.0,
            key="conductivity_" + preset_choice
        )
        organic_carbon_value = st.number_input(
            "Organic Carbon",
            min_value=0.0,
            value=default_values["Organic_carbon"],
            step=0.1,
            key="organic_carbon_" + preset_choice
        )
        trihalomethanes_value = st.number_input(
            "Trihalomethanes",
            min_value=0.0,
            value=default_values["Trihalomethanes"],
            step=0.5,
            key="trihalomethanes_" + preset_choice
        )
        turbidity_value = st.number_input(
            "Turbidity",
            min_value=0.0,
            value=default_values["Turbidity"],
            step=0.1,
            key="turbidity_" + preset_choice
        )

    # st.form_submit_button returns True only when the user clicks the button
    predict_clicked = st.form_submit_button("Predict Water Potability")

# Step 4: Collect inputs, build a DataFrame, and run prediction when the button is clicked
if predict_clicked:
    # Put all 9 values into a dictionary using the exact column names expected by the model
    input_dict = {
        "ph": [ph_value],
        "Hardness": [hardness_value],
        "Solids": [solids_value],
        "Chloramines": [chloramines_value],
        "Sulfate": [sulfate_value],
        "Conductivity": [conductivity_value],
        "Organic_carbon": [organic_carbon_value],
        "Trihalomethanes": [trihalomethanes_value],
        "Turbidity": [turbidity_value]
    }

    # Convert the dictionary into a 1-row Pandas DataFrame
    input_df = pd.DataFrame(input_dict)

    # Generate the class prediction (0 or 1) using the loaded pipeline
    prediction = int(model.predict(input_df)[0])

    # Step 5: Display the prediction result clearly
    st.header("Prediction Result")

    if prediction == 1:
        st.success("POTABLE\n\nThe model classified this sample as potable.")
    else:
        st.error("NON-POTABLE\n\nThe model classified this sample as non-potable.")

    # Check if the model supports predict_proba() to show estimated probabilities
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]

        # Check model.classes_ so we match each probability to the correct class label
        classes = list(model.classes_)
        non_potable_index = classes.index(0)
        potable_index = classes.index(1)

        non_potable_percent = probabilities[non_potable_index] * 100
        potable_percent = probabilities[potable_index] * 100

        st.subheader("Estimated Class Probabilities")
        st.write(f"Non-potable (Class 0): {non_potable_percent:.2f}%")
        st.write(f"Potable (Class 1): {potable_percent:.2f}%")
        st.write(
            "Note: These values are model-estimated probabilities from training patterns, "
            "not guaranteed confidence or laboratory safety measurements."
        )

# Step 6: Show educational background and the required safety disclaimer
st.header("About This System")
st.write(
    "- **What is water potability?** Whether water is labeled as suitable for human drinking "
    "(1 = Potable, 0 = Non-potable).\n"
    "- **Which nine measurements are used?** pH, Hardness, Solids, Chloramines, Sulfate, "
    "Conductivity, Organic Carbon, Trihalomethanes, and Turbidity.\n"
    "- **How does the model work?** It takes your 9 inputs, applies the saved preprocessing "
    "steps, and predicts the class using patterns learned from the training dataset.\n"
    "- **Why is laboratory testing still necessary?** These 9 numbers do not measure "
    "bacteria, viruses, heavy metals, or other harmful contaminants."
)

st.warning(
    "This application is an educational Machine Learning prediction tool. "
    "Its predictions are not a guarantee of drinking-water safety. Always rely on "
    "approved laboratory testing and relevant public-health authorities before "
    "deciding whether water is safe to drink."
)
