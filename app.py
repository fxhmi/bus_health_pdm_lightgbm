# import gradio as gr
# import pandas as pd
# import joblib
# import shap
# import os

# # =============================
# # Load model and data
# # =============================
# output_dir = "/Users/fahmi.taib/Desktop/pdm_pipeline_output"

# model_path = os.path.join(output_dir, "best_model_lightgbm.pkl")
# shap_path = os.path.join(output_dir, "shap_mean_abs.csv")
# X_path = os.path.join(output_dir, "X_features.csv")  # training features reference

# # Load trained model
# model = joblib.load(model_path)

# # Load SHAP importance
# shap_values = pd.read_csv(shap_path).sort_values("mean_abs_shap", ascending=False)

# # Load training feature names (ensures alignment with model)
# X_train = pd.read_csv(X_path)
# train_features = X_train.columns.tolist()

# # Load features for buses and align with training
# bus_files = {
#     "WA9479M": os.path.join(output_dir, "WA9479M_features.csv"),
#     "WB872U": os.path.join(output_dir, "WB872U_features.csv"),
#     "WB915L": os.path.join(output_dir, "WB915L_features.csv"),
# }

# bus_data = {}
# for bus, path in bus_files.items():
#     df = pd.read_csv(path)

#     # Preserve timestamp if it exists
#     timestamp_col = df["timestamp"] if "timestamp" in df.columns else None

#     # Keep only training features that exist in this file
#     common_cols = [col for col in train_features if col in df.columns]
#     df_aligned = df[common_cols]

#     # Reindex to ensure same order & fill missing with 0
#     df_aligned = df_aligned.reindex(columns=train_features, fill_value=0)

#     # Add timestamp back (if exists)
#     if timestamp_col is not None:
#         df_aligned.insert(0, "timestamp", timestamp_col)

#     bus_data[bus] = df_aligned


# # =============================
# # Gradio inference function
# # =============================
# def check_bus_health(bus_id, n_rows=5):
#     if bus_id not in bus_data:
#         return f"Bus {bus_id} data not found", None, None, None

#     # Ensure same feature alignment as training
#     df = bus_data[bus_id]
#     df_numeric = df.reindex(columns=train_features, fill_value=0)

#     # Predict anomaly probabilities
#     preds = model.predict_proba(df_numeric)[:, 1]  # probability of anomaly

#     # ===== Recent readings with timestamp =====
#     recent_with_ts = df.tail(n_rows).copy()
#     recent_with_ts["anomaly_score"] = preds[-n_rows:]
#     recent_with_ts["status"] = ["⚠️ Check" if s > 0.5 else "✅ Healthy" for s in recent_with_ts["anomaly_score"]]

#     # Columns to show in timestamped table
#     cols_to_show_ts = []
#     if "timestamp" in recent_with_ts.columns:
#         cols_to_show_ts.append("timestamp")
#     cols_to_show_ts += ["anomaly_score", "status"]
#     recent_with_ts = recent_with_ts[cols_to_show_ts]

#     # ===== Recent readings without timestamp (old table) =====
#     recent_no_ts = df.tail(n_rows).copy()
#     recent_no_ts["anomaly_score"] = preds[-n_rows:]
#     recent_no_ts["status"] = ["⚠️ Check" if s > 0.5 else "✅ Healthy" for s in recent_no_ts["anomaly_score"]]

#     # Show all columns except timestamp in this table
#     if "timestamp" in recent_no_ts.columns:
#         recent_no_ts = recent_no_ts.drop(columns=["timestamp"])

#     # ===== SHAP importance =====
#     top_features = shap_values.head(10)

#     return (
#         f"Bus {bus_id} health check completed. Showing last {n_rows} readings.",
#         recent_no_ts,
#         recent_with_ts,
#         top_features
#     )


# # =============================
# # Build Gradio UI
# # =============================
# with gr.Blocks(title="Bus Health Prototype") as demo:
#     gr.Markdown("# 🚌 Bus Health Prototype")
#     gr.Markdown("Check bus anomaly risk using trained LightGBM model.")

#     with gr.Row():
#         bus_choice = gr.Dropdown(choices=list(bus_files.keys()), label="Select Bus")
#         n_rows = gr.Slider(1, 20, value=5, step=1, label="Show last N readings")

#     run_btn = gr.Button("Run Health Check ✅")

#     output_text = gr.Textbox(label="Status", interactive=False)

#     output_table_ts = gr.Dataframe(label="Overview Predictions")

#     output_table_old = gr.Dataframe(label="Detailed Predictions")
    
#     # output_shap = gr.Dataframe(label="Top Important Features (SHAP)")

#     run_btn.click(
#         fn=check_bus_health,
#         inputs=[bus_choice, n_rows],
#         # outputs=[output_text, output_table_old, output_table_ts, output_shap]
#         outputs=[output_text, output_table_old, output_table_ts]
#     )

# # =============================
# # Run locally
# # =============================
# if __name__ == "__main__":
#     demo.launch(server_name="0.0.0.0", server_port=7860)

# DEPLOYMENT VERSION - USING RELATIVE PATHS

import gradio as gr
import pandas as pd
import joblib
import shap
import os

# =============================
# Load model and data
# =============================
# Use relative paths assuming these files are in the same directory as app.py
model_path = "best_model_lightgbm.pkl"
shap_path = "shap_mean_abs.csv"
X_path = "X_features.csv"  # training features reference

# Load trained model
model = joblib.load(model_path)

# Load SHAP importance
shap_values = pd.read_csv(shap_path).sort_values("mean_abs_shap", ascending=False)

# Load training feature names (ensures alignment with model)
X_train = pd.read_csv(X_path)
train_features = X_train.columns.tolist()

# Load features for buses and align with training
bus_files = {
    "WA9479M": "WA9479M_features.csv",
    "WB872U": "WB872U_features.csv",
    "WB915L": "WB915L_features.csv",
}

bus_data = {}
for bus, path in bus_files.items():
    df = pd.read_csv(path)

    # Preserve timestamp if it exists
    timestamp_col = df["timestamp"] if "timestamp" in df.columns else None

    # Keep only training features that exist in this file
    common_cols = [col for col in train_features if col in df.columns]
    df_aligned = df[common_cols]

    # Reindex to ensure same order & fill missing with 0
    df_aligned = df_aligned.reindex(columns=train_features, fill_value=0)

    # Add timestamp back (if exists)
    if timestamp_col is not None:
        df_aligned.insert(0, "timestamp", timestamp_col)

    bus_data[bus] = df_aligned


# =============================
# Gradio inference function
# =============================
def check_bus_health(bus_id, n_rows=5):
    if bus_id not in bus_data:
        return f"Bus {bus_id} data not found", None, None, None

    # Ensure same feature alignment as training
    df = bus_data[bus_id]
    df_numeric = df.reindex(columns=train_features, fill_value=0)

    # Predict anomaly probabilities
    preds = model.predict_proba(df_numeric)[:, 1]  # probability of anomaly

    # ===== Recent readings with timestamp =====
    recent_with_ts = df.tail(n_rows).copy()
    recent_with_ts["anomaly_score"] = preds[-n_rows:]
    recent_with_ts["status"] = ["⚠️ Check" if s > 0.5 else "✅ Healthy" for s in recent_with_ts["anomaly_score"]]

    # Columns to show in timestamped table
    cols_to_show_ts = []
    if "timestamp" in recent_with_ts.columns:
        cols_to_show_ts.append("timestamp")
    cols_to_show_ts += ["anomaly_score", "status"]
    recent_with_ts = recent_with_ts[cols_to_show_ts]

    # ===== Recent readings without timestamp (old table) =====
    recent_no_ts = df.tail(n_rows).copy()
    recent_no_ts["anomaly_score"] = preds[-n_rows:]
    recent_no_ts["status"] = ["⚠️ Check" if s > 0.5 else "✅ Healthy" for s in recent_no_ts["anomaly_score"]]

    # Show all columns except timestamp in this table
    if "timestamp" in recent_no_ts.columns:
        recent_no_ts = recent_no_ts.drop(columns=["timestamp"])

    # ===== SHAP importance =====
    top_features = shap_values.head(10)

    return (
        f"Bus {bus_id} health check completed. Showing last {n_rows} readings.",
        recent_no_ts,
        recent_with_ts,
        top_features
    )

# =============================
# Build Gradio UI
# =============================
with gr.Blocks(title="Bus Health Prototype") as demo:
    gr.Markdown("# 🚌 Bus Health Prototype")
    gr.Markdown("Check bus anomaly risk using trained LightGBM model.")

    with gr.Row():
        bus_choice = gr.Dropdown(choices=list(bus_files.keys()), label="Select Bus")
        n_rows = gr.Slider(1, 20, value=5, step=1, label="Show last N readings")

    run_btn = gr.Button("Run Health Check ✅")

    output_text = gr.Textbox(label="Status", interactive=False)

    output_table_ts = gr.Dataframe(label="Overview Predictions")

    output_table_old = gr.Dataframe(label="Detailed Predictions")
    
    run_btn.click(
        fn=check_bus_health,
        inputs=[bus_choice, n_rows],
        outputs=[output_text, output_table_old, output_table_ts]
    )

if __name__ == "__main__":
    demo.launch()
