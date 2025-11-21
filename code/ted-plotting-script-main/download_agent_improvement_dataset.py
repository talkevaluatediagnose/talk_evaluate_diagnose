import os
import shutil
import zipfile

from huggingface_hub import hf_hub_download


repo_id = "talkdiagnose/talk_evaluate_diagnose"
filename = "sanitized_agent_improvement_logs_v1.zip"

print("Downloading Dataset from Hugging Face Hub...")

temp_path = hf_hub_download(
    repo_id=repo_id,
    repo_type="dataset",
    filename=filename,
    token=None
)

print("Moving Downloaded File to Current Directory...")

dst = os.path.join(os.getcwd(), filename)
shutil.copy2(temp_path, dst)

print("Unzipping Downloaded File...")

with zipfile.ZipFile(filename, "r") as zip_ref:
    zip_ref.extractall()

print("Finished Downloading and Unzipping Dataset.")