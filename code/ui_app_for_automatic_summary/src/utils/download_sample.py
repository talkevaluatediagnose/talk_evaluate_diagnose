import os
import shutil

from huggingface_hub import hf_hub_download

def main():
    repo_id = "talkdiagnose/talk_evaluate_diagnose"
    filename = "final_error_summary.csv"

    print("Downloading error summary from Hugging Face Hub...")

    temp_path = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=filename,
        token=None
    )

    print("Moving Downloaded File to Current Directory...")

    os.makedirs("error_summary", exist_ok=True)
    dst = os.path.join(os.getcwd(), "error_summary", filename)
    shutil.copy2(temp_path, dst)

if __name__ == "__main__":
    main()