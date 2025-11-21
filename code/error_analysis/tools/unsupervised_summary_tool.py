import pandas as pd
import json
import os
from typing import List, Dict, Any, Optional
from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential

from summarization_prompt_template import (
    UNSUPERVISED_ERROR_SUMMARIZATION_PROMPT_TEMPLATE,
    MAJORITY_VOTE_PROMPT_TEMPLATE,
    CLUSTERING_PROMPT_TEMPLATE,
)

class ErrorSummarizationTool:
    """
    A tool for summarizing agent response errors based on LLM evaluations.
    """

    def __init__(
        self,
        folder_path: str,
        csv_path: str,
        output_path: str,
        final_summary_csv_path: str,
        model_name: str,
        verbose: bool = True
    ):
        self.folder_path = folder_path
        self.csv_path = csv_path
        self.output_path = output_path
        self.final_summary_csv_path = final_summary_csv_path
        self.model_name = model_name
        self.verbose = verbose

        # Load Azure OpenAI credentials from environment variables
        endpoint = os.environ.get("AZUREAI_BASE_URL")
        subscription_key = os.environ.get("AZUREAI_API_KEY")
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION")

        if not all([endpoint, subscription_key, api_version]):
            raise EnvironmentError(
                "Please set AZUREAI_BASE_URL, AZUREAI_API_KEY, and AZURE_OPENAI_API_VERSION in your environment."
            )
        self._log("\n--- Initialized ErrorSummarizationTool with the following Azure settings: ---\n")
        self._log(f"Using Azure OpenAI endpoint: {endpoint}, model: {model_name}, api_version: {api_version}, subscription_key: {'*' * (len(subscription_key) - 4) + subscription_key[-4:] if subscription_key else None}")
        self._log("\n")
        
        # Initialize Azure OpenAI client
        # if endpoint.endswith("/models"):
        #     endpoint = endpoint.rsplit("/models", 1)[0]
        # self.client = AzureOpenAI(
        #     api_version=api_version,
        #     azure_endpoint=endpoint,
        #     api_key=subscription_key,
        # )
        
        # Initialize Azure AI Inference client
        self.client = ChatCompletionsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(subscription_key),
        )
        
    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def load_and_filter_errors(self) -> (pd.DataFrame, List[str]):
        df = pd.read_csv(self.csv_path)
        score_cols = [col for col in df.columns if col.startswith('pred_') and col.endswith('_score')]

        def is_error_row(row):
            scores = row[score_cols].values
            return (all(s == 0 for s in scores) or (0 in scores and 1 in scores))

        error_df = df[df.apply(is_error_row, axis=1)].copy()
        error_df.reset_index(drop=True, inplace=True)
        self._log(f"\n--- Loaded {len(error_df)} error rows from {self.csv_path} ---\n")
        return error_df, score_cols

    def summarize_errors(self, df: pd.DataFrame, score_cols: List[str]) -> pd.DataFrame:
        summary_df = df.copy()
        summary_df['final_error_type'] = None

        for idx, row in summary_df.iterrows():
            scores = row[score_cols].values
            final_error_type = None

            if all(s == 0 for s in scores):
                explanation = row['pred_0']
                if pd.notnull(explanation):
                    query = UNSUPERVISED_ERROR_SUMMARIZATION_PROMPT_TEMPLATE.format(
                        subgoals=row['subgoal_detail'],
                        explanation=explanation
                    )
                    pred = self.client.complete(
                        messages=[{"role": "user", "content": query}],
                        # messages=[
                        #     UserMessage(content=query)
                        # ],
                        max_tokens=10240,
                        temperature=1,
                        model=self.model_name,
                        response_format="json_object"
                    )
                    rsp = json.loads(pred.choices[0].message.content, strict=False)
                    final_error_type = rsp['error_type']
                    self._log(f"Row {idx} error type: {final_error_type}")

            elif 0 in scores and 1 in scores:
                error_types = []
                for pred_col in [col for col in summary_df.columns if col.startswith('pred_') and not col.endswith('_score')]:
                    explanation = row[pred_col]
                    if pd.notnull(explanation):
                        query = UNSUPERVISED_ERROR_SUMMARIZATION_PROMPT_TEMPLATE.format(
                            subgoals=row['subgoal_detail'],
                            explanation=explanation
                        )
                        pred = self.client.complete(
                            messages=[{"role": "user", "content": query}],
                            max_tokens=10240,
                            temperature=1,
                            model=self.model_name,
                            response_format="json_object"
                        )
                        rsp = json.loads(pred.choices[0].message.content, strict=False)
                        error_type = rsp['error_type']
                        self._log(f"Row {idx} pred {pred_col} error type: {error_type}")
                        error_types.append(error_type)
                if error_types:
                    # LLM majority vote
                    query = MAJORITY_VOTE_PROMPT_TEMPLATE.format(
                        error_type_list=json.dumps(error_types, indent=2)
                    )
                    pred = self.client.complete(
                        messages=[{"role": "user", "content": query}],
                        max_tokens=10240,
                        temperature=1,
                        model=self.model_name,
                        response_format="json_object"
                    )
                    rsp = json.loads(pred.choices[0].message.content, strict=False)
                    final_error_type = rsp['most_probable_error_type']
                    self._log(f"Row {idx} final error type after LLM majority vote: {final_error_type}")

            summary_df.at[idx, 'final_error_type'] = final_error_type

        return summary_df

    def cluster_error_types(self, summary_df: pd.DataFrame) -> pd.DataFrame:
        error_types_dict = {str(idx): et for idx, et in summary_df["final_error_type"].items()}
        all_subgoals = summary_df['subgoal_detail'].unique().tolist()
        query = CLUSTERING_PROMPT_TEMPLATE.format(
            error_types=json.dumps(error_types_dict, indent=2),
            subgoals=json.dumps(all_subgoals, indent=2)
        )
        pred = self.client.complete(
            messages=[{"role": "user", "content": query}],
            max_tokens=10240,
            temperature=1,
            model=self.model_name,
            response_format="json_object"
        )
        cluster_rsp = json.loads(pred.choices[0].message.content, strict=False)
        self._log(f"\n--- Clustering Results ---\n{cluster_rsp}")

        summary_df['cluster_label'] = None
        for cluster in cluster_rsp['clusters']:
            cluster_label = cluster['cluster_label']
            error_ids = cluster['error_ids']
            for error_id in error_ids:
                idx = int(error_id)
                if idx < len(summary_df):
                    summary_df.at[idx, 'cluster_label'] = cluster_label
        self._log(f"After clustering, we have {summary_df['cluster_label'].nunique()} unique clusters.")
        self._log(f"List of clusters: {summary_df['cluster_label'].unique().tolist()}")
        self._log("\n")
        return summary_df

    def merge_with_original(self, summary_df: pd.DataFrame):
        original_sbb_df = pd.read_csv(self.csv_path)
        key_cols = ['filename', 'subgoal_idx', 'sample_idx']
        final_df = pd.merge(
            original_sbb_df,
            summary_df[['final_error_type', 'cluster_label'] + key_cols],
            on=key_cols,
            how='left'
        )
        final_df.to_csv(self.final_summary_csv_path, index=False)
        self._log(f"\nSaved final summary with original data to {self.final_summary_csv_path}")

    def run(self):
        error_df, score_cols = self.load_and_filter_errors()
        summary_df = self.summarize_errors(error_df, score_cols)
        summary_df = self.cluster_error_types(summary_df)
        summary_df.to_csv(self.output_path, index=False)
        self._log(f"Saved clustered error summary to {self.output_path}")
        self.merge_with_original(summary_df)

# --- Example usage ---
if __name__ == "__main__":
    folder_path = './test_logs/shop_floor_agent/logs_Mock_static_MTMT_wo_response_1/'
    tool = ErrorSummarizationTool(
        folder_path=folder_path,
        csv_path=folder_path + 'stable_sbb_exp_5.csv',
        output_path=folder_path + 'error_rows_unsupervised_5.csv',
        final_summary_csv_path=folder_path + 'final_error_summary_5.csv',
        model_name="gpt-4.1",
        verbose=True
    )
    tool.run()
