import json
import pandas as pd
import os
import re
from typing import Dict, Any, Optional

class LogConverter:
    """
    A class to convert multiple log files into a DataFrame for analysis.
    It extracts judge model inputs and subgoal details from the logs.
    """

    def __init__(self):
        self.scores_df_sbb = pd.DataFrame(
            columns=["sample_idx", "subgoal_idx", "subgoal_detail", "judge_model_input"]
        )

    @staticmethod
    def load_json(file_path: str) -> Dict[str, Any]:
        """Load a JSON file and return its content."""
        with open(file_path, 'r', encoding='utf-8') as file:
            return json.load(file)

    def extract_judge_model_input(self, sample_idx: int, raw_running_sample: Dict[str, Any], filename: Optional[str] = None):
        score_meta_data = raw_running_sample["scores"]
        meta_data = raw_running_sample.get("metadata", {})
        assert "subgoals" in meta_data, f"Subgoals not found in metadata for sample {sample_idx} in file {filename}"
        subgoals = meta_data["subgoals"]
        subgoals_details = [subgoal["details"] for subgoal in subgoals if "details" in subgoal]
        scores_ls_sbb = []

        for score_name, score_value in score_meta_data.items():
            if score_name == "model_graded_fact_subgoals_breakdown":
                assert "metadata" in score_value, f"Metadata not found in score_value for sample {sample_idx} in file {filename}"
                sbb_input = score_value["metadata"]["grading"][0]["content"]
                responses_dict_for_n_trials_judge = score_value["metadata"]["resp_dict_for_n_trials_judge"]

                split_input = [i for i in sbb_input.split("****************************************************************************************************\n") if i]
                assert len(split_input) == len(subgoals_details), f"Mismatch in number of subgoals and inputs in sample {sample_idx} for file {filename}"
                assert len(responses_dict_for_n_trials_judge) == len(subgoals_details), f"Mismatch in number of subgoals and responses in sample {sample_idx} for file {filename}"

                for input_str, resp_for_n_trials in zip(split_input, responses_dict_for_n_trials_judge.values()):
                    subgoal_idx_input = int(re.search(r"Subgoal Idx: (\d+)", input_str).group(1))
                    subgoal_idx_resp = int(re.search(r"Subgoal Idx: (\d+)", resp_for_n_trials["0"]["reason_str"]).group(1))

                    assert subgoal_idx_input == subgoal_idx_resp, f"Subgoal index mismatch in sample {sample_idx} for file {filename}: {subgoal_idx_input} != {subgoal_idx_resp}"
                    
                    pred_dict = {f"pred_{i}": resp["completion"] for i, resp in resp_for_n_trials.items()}
                    pred_score_dict = {f"pred_{i}_score": resp["correct_int"] for i, resp in resp_for_n_trials.items()}

                    tmp = {
                        "sample_idx": sample_idx,
                        "subgoal_idx": subgoal_idx_input,
                        "subgoal_detail": subgoals_details[subgoal_idx_input],
                        "judge_model_input": input_str,
                        "filename": filename
                    }
                    tmp.update(pred_dict)
                    tmp.update(pred_score_dict)
                    scores_ls_sbb.append(tmp)
                
            elif score_name == "model_graded_fact_subgoals_auc":
                assert "metadata" in score_value, f"Metadata not found in score_value for sample {sample_idx} in file {filename}"
                sbb_input = score_value["metadata"]["grading"][0]["content"]
                responses_dict_for_n_trials_judge = score_value["metadata"]["resp_dict_for_n_trials_judge"]
                progress_perturn = score_value["metadata"]["progress_perturn"]
                norm_progress_perturn = score_value["metadata"]["norm_progress_perturn"]

                split_input = [i for i in sbb_input.split("****************************************************************************************************\n") if i]
                assert len(split_input) == len(subgoals_details), f"Mismatch in number of subgoals and inputs in sample {sample_idx} for file {filename}"
                assert len(responses_dict_for_n_trials_judge) == len(subgoals_details), f"Mismatch in number of subgoals and responses in sample {sample_idx} for file {filename}"

                for input_str, resp_for_n_trials in zip(split_input, responses_dict_for_n_trials_judge.values()):
                    subgoal_idx_input = int(re.search(r"Subgoal Idx: (\d+)", input_str).group(1))
                    subgoal_idx_resp = int(re.search(r"Subgoal Idx: (\d+)", resp_for_n_trials["0"]["reason_str"]).group(1))

                    assert subgoal_idx_input == subgoal_idx_resp, f"Subgoal index mismatch in sample {sample_idx} for file {filename}: {subgoal_idx_input} != {subgoal_idx_resp}"
                    
                    pred_dict = {f"pred_{i}": resp["completion"] for i, resp in resp_for_n_trials.items()}
                    pred_score_dict = {f"pred_{i}_score": resp["correct_int"] for i, resp in resp_for_n_trials.items()}

                    tmp = {
                        "sample_idx": sample_idx,
                        "subgoal_idx": subgoal_idx_input,
                        "subgoal_detail": subgoals_details[subgoal_idx_input],
                        "judge_model_input": input_str,
                        "filename": filename
                    }
                    tmp.update(pred_dict)
                    tmp.update(pred_score_dict)
                    tmp.update({"progress_perturn": progress_perturn})
                    tmp.update({"norm_progress_perturn": norm_progress_perturn})
                    scores_ls_sbb.append(tmp)
                

        if scores_ls_sbb:
            self.scores_df_sbb = pd.concat([self.scores_df_sbb, pd.DataFrame(scores_ls_sbb)], ignore_index=True)

    def iterate_samples(self, json_dataset: Dict[str, Any], filename: Optional[str] = None):
        scores = json_dataset["samples"]
        for sample_idx, raw_running_sample in enumerate(scores):
            message_idx = raw_running_sample.get("id", sample_idx)
            self.extract_judge_model_input(message_idx, raw_running_sample, filename=filename)

    def iterate_folder(self, folder_path: str, output_filename: str = "aggregated_scores_sbb.csv"):
        """
        Iterate through all JSON files in a folder and process them.
        """
        for file_name in os.listdir(folder_path):
            if file_name.endswith('.json'):
                file_path = os.path.join(folder_path, file_name)
                json_dataset = self.load_json(file_path)
                self.iterate_samples(json_dataset, filename=file_name)

        self.scores_df_sbb.sort_values(by=["sample_idx", "subgoal_idx"], inplace=True)
        self.scores_df_sbb.reset_index(drop=True, inplace=True)
        self.scores_df_sbb.to_csv(os.path.join(folder_path, output_filename), index=False)

if __name__ == "__main__":
    # Example usage
    converter = LogConverter()
    converter.iterate_folder('test_logs', output_filename='aggregated_scores_sbb.csv')