# Reproducibility Repository for the paper: "Talk, Evaluate, Diagnose: User-aware Agent Evaluation with Automated Error Analysis"

## Python Version Requirements
Tested on Python 3.13.3

## OS Requirements
MacOS or Linux.

## Project Setup
1. Navigate to the code directory.
   ```bash
    cd /path/to/talk_evaluate_diagnose/code
   ```

2. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install the required dependencies using pip:

   ```bash
   pip install -r requirements.txt
   ```

<br>

## Talk Evaluate Diagnose (TED) Plotting
To reproduce the same experimental results from [our paper](https://openreview.net/forum?id=fHsVNklKOc) (section 5 and appendix), ensure you have followed the project setup instructions above, and run the following commands.

1. From the code directory, navigate to the TED plotting script directory:
   ```bash
   cd ted-plotting-script-main
   ```

2. Run the regeneration script:
    ```bash
    ./regenerate_test_results.sh
    ```

The generated results (pdf files containing plots) will be stored in
-  [`ted-plotting-script-main/sanitized_logs_v1/tau2bench/plots`](./code/ted-plotting-script-main/sanitized_logs_v1/tau2bench/plots)
- [`ted-plotting-script-main/sanitized_logs_v1/toolsandbox/plots`](./code/ted-plotting-script-main/sanitized_logs_v1/toolsandbox/plots)

The above plots correspond to Table 1, 5 and Figure 5, 6, 7 in our paper.

### TED plotting using agent improvement logs
To reproduce the TED plotting using agent improvement logs instead, follow these steps:

1. From the code directory, navigate to the TED plotting script directory:
   ```bash
   cd ted-plotting-script-main
   ```

2. Run the regeneration script:
    ```bash
    ./regenerate_agent_improvement_test_results.sh
    ```
   
The generated results (pdf files containing plots) will be stored in the subfolders of [`ted-plotting-script-main/agent_improvement_logs`](./code/ted-plotting-script-main/agent_improvement_logs).

The above plots correspond to Table 2 in our paper.
  
<br>

## Error Analysis
This step is to identify common errors made by the agent. Since it involves using LLM, the error summarization results may look different from our paper. You may choose to skip this section and proceed to the next section (UI Application for Automatic Summary and Error Analysis) as we have stored the error summarization logs from our experiments.
If you would still like to run this step, ensure you have followed the project setup instructions above, and run the following commands.
Follow these steps to reproduce the results from the error analysis section of our paper:

**Note:**  
The summarization step requires access to Azure AI Inference SDK and may incur API costs.


1. Setting Up Environment Variables
Before running, make sure you have exported your Azure AI Inference credentials in your terminal.

   ```
   export AZUREAI_BASE_URL=
   export AZURE_OPENAI_API_VERSION=
   export AZUREAI_API_KEY=
   ```

2. From the root directory, navigate to the error analysis directory.
   ```bash
   cd error_analysis
   ```

3. Run the error analysis script to regenerate the test results:
   ```bash
   ./regenerate_error_analysis_test_results.sh
   ```

The generated error analysis results will be stored at:
- [`sanitized_logs_v1/tau2bench/gpt-4o-mini/nonexpert/final_error_summary.csv`](./code/error_analysis/sanitized_logs_v1/tau2bench/gpt-4o-mini/nonexpert/final_error_summary.csv).

<br>

## UI Application for Automatic Summary and Error Analysis
To recreate the plot from section 5, figure 3, of [our paper](https://openreview.net/forum?id=fHsVNklKOc). Run the Streamlit UI application for automatic summary and error analysis by following these steps:

1. From the code directory, navigate to the UI directory.
    ```bash
    cd ui_app_for_automatic_summary
    ```

2. Option 1 (for if you have skipped the "Error Analysis" section above):
   To reproduce the results as shown in the figure 3 and 4 of our paper, download our error analysis results by running the following command:
   ```bash
   python src/utils/download_sample.py
   ```

   Option 2: If you have already run the error analysis regeneration script as described in the "Error Analysis" section above, move the generated `final_error_summary.csv` file to the `ui_app_for_automatic_summary/error_summary/` directory.


3. Run the Streamlit application to view the experimental results from our paper.
    ```bash
    streamlit run src/app.py
    ```
   
