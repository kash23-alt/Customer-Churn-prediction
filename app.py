import io

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")
st.title("Customer Churn Prediction")
st.write("Upload customer data, train a classifier, and identify customers who may churn.")


upload = st.file_uploader("Upload a CSV file", type=["csv"])
if upload is None:
	st.info("Your CSV should contain one row per customer and a churn outcome column, such as `Churn`.")
	st.stop()

try:
	data = pd.read_csv(upload)
except Exception as exc:
	st.error(f"Could not read the CSV file: {exc}")
	st.stop()

if data.empty or len(data.columns) < 2:
	st.error("The CSV needs at least one feature column and one churn outcome column.")
	st.stop()

st.subheader("Data preview")
st.dataframe(data.head(10), use_container_width=True)
left, right = st.columns(2)
left.metric("Customers", f"{len(data):,}")
right.metric("Columns", len(data.columns))

target = st.selectbox("Select the churn outcome column", options=list(data.columns))
valid_data = data.dropna(subset=[target]).copy()
if valid_data[target].nunique() < 2:
	st.error("The selected outcome column must contain at least two classes.")
	st.stop()

features = [column for column in valid_data.columns if column != target]
if not features:
	st.error("No feature columns are available.")
	st.stop()

st.subheader("Model settings")
model_name = st.selectbox("Classifier", ["Random Forest", "Logistic Regression"])
test_size = st.slider("Test set size (%)", min_value=10, max_value=40, value=20) / 100
seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)

if st.button("Train churn model", type="primary"):
	X = valid_data[features].copy()
	y = valid_data[target].copy()
	# Treat IDs as identifiers rather than numeric quantities when they are unique.
	for column in X.columns:
		if X[column].nunique(dropna=True) == len(X) and not pd.api.types.is_numeric_dtype(X[column]):
			X[column] = X[column].astype("string")

	numeric_features = X.select_dtypes(include="number").columns.tolist()
	categorical_features = [column for column in X.columns if column not in numeric_features]
	numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
	if model_name == "Logistic Regression":
		numeric_steps.append(("scaler", StandardScaler()))
	transformers = []
	if numeric_features:
		transformers.append(("numeric", Pipeline(numeric_steps), numeric_features))
	if categorical_features:
		transformers.append(
			(
				"categorical",
				Pipeline(
					[
						("imputer", SimpleImputer(strategy="most_frequent")),
						("onehot", OneHotEncoder(handle_unknown="ignore")),
					]
				),
				categorical_features,
			)
		)

	if model_name == "Random Forest":
		classifier = RandomForestClassifier(
			n_estimators=300,
			class_weight="balanced",
			random_state=int(seed),
			n_jobs=-1,
		)
	else:
		classifier = LogisticRegression(
			class_weight="balanced",
			max_iter=1000,
			random_state=int(seed),
		)

	stratify = y if y.value_counts().min() >= 2 else None
	try:
		X_train, X_test, y_train, y_test = train_test_split(
			X, y, test_size=test_size, random_state=int(seed), stratify=stratify
		)
		model = Pipeline(
			[("preprocessor", ColumnTransformer(transformers)), ("classifier", classifier)]
		)
		model.fit(X_train, y_train)
		predictions = model.predict(X_test)
	except Exception as exc:
		st.error(f"Model training failed: {exc}")
		st.stop()

	st.session_state["churn_model"] = model
	st.session_state["churn_features"] = features
	st.session_state["churn_classes"] = list(model.named_steps["classifier"].classes_)

	st.subheader("Evaluation on held-out customers")
	st.metric("Accuracy", f"{accuracy_score(y_test, predictions):.1%}")
	labels = model.named_steps["classifier"].classes_
	matrix, report_col = st.columns(2)
	with matrix:
		st.caption("Confusion matrix")
		st.dataframe(
			pd.DataFrame(
				confusion_matrix(y_test, predictions, labels=labels),
				index=[f"Actual: {label}" for label in labels],
				columns=[f"Predicted: {label}" for label in labels],
			),
			use_container_width=True,
		)
	with report_col:
		st.caption("Classification report")
		report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
		st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

	st.subheader("Score customers")
	st.write("Upload a second CSV with the same feature columns, or score the uploaded dataset.")
	scoring_upload = st.file_uploader("Optional: upload customers to score", type=["csv"], key="score_csv")
	if scoring_upload is not None:
		try:
			scoring_data = pd.read_csv(scoring_upload)
			missing = [column for column in features if column not in scoring_data.columns]
			if missing:
				st.error(f"Scoring file is missing required columns: {', '.join(missing)}")
			else:
				score_X = scoring_data[features]
				scored = scoring_data.copy()
				scored["Predicted churn"] = model.predict(score_X)
				if hasattr(model, "predict_proba"):
					probabilities = model.predict_proba(score_X)
					positive_class = labels[-1]
					scored["Churn probability"] = probabilities[:, list(labels).index(positive_class)]
				st.dataframe(scored.head(20), use_container_width=True)
				st.download_button(
					"Download scored customers",
					scored.to_csv(index=False).encode("utf-8"),
					file_name="churn_predictions.csv",
					mime="text/csv",
				)
		except Exception as exc:
			st.error(f"Could not score this file: {exc}")
	else:
		scored = data.copy()
		score_X = data[features]
		scored["Predicted churn"] = model.predict(score_X)
		if hasattr(model, "predict_proba"):
			probabilities = model.predict_proba(score_X)
			scored["Churn probability"] = probabilities[:, list(labels).index(labels[-1])]
		st.dataframe(scored.head(20), use_container_width=True)
		st.download_button(
			"Download predictions",
			scored.to_csv(index=False).encode("utf-8"),
			file_name="churn_predictions.csv",
			mime="text/csv",
		)
