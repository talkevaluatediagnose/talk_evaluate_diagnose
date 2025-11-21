import os
import argparse
from convert_multiple_logs_to_df import LogConverter
from unsupervised_summary_tool import ErrorSummarizationTool

def main():
    parser = argparse.ArgumentParser(description="End-to-end workflow: Convert logs and do  automatic error summarization.")
    parser.add_argument('--logs_folder', type=str, default='./test_logs/shop_floor_agent/logs_Mock_static_MTMT_wo_response_1/',
                        help='Folder containing log JSON files')
    parser.add_argument('--aggregated_csv', type=str, default='aggregated_scores_sbb.csv',
                        help='Filename for aggregated CSV output')
    parser.add_argument('--error_rows_csv', type=str, default='error_rows_unsupervised.csv',
                        help='Filename for error rows CSV output')
    parser.add_argument('--final_summary_csv', type=str, default='final_error_summary.csv',
                        help='Filename for final summary CSV output')
    parser.add_argument('--model_name', type=str, default='gpt-4.1',
                        help='Azure OpenAI model name')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')

    args = parser.parse_args()

    logs_folder = args.logs_folder
    aggregated_csv = os.path.join(logs_folder, args.aggregated_csv)
    error_rows_csv = os.path.join(logs_folder, args.error_rows_csv)
    final_summary_csv = os.path.join(logs_folder, args.final_summary_csv)

    print("Step 1: Converting logs to DataFrame...")
    converter = LogConverter()
    converter.iterate_folder(logs_folder, output_filename=args.aggregated_csv)
    print(f"Aggregated CSV saved to: {aggregated_csv}")

    print("Step 2: Running unsupervised error summarization...")
    summary_tool = ErrorSummarizationTool(
        folder_path=logs_folder,
        csv_path=aggregated_csv,
        output_path=error_rows_csv,
        final_summary_csv_path=final_summary_csv,
        model_name=args.model_name,
        verbose=args.verbose
    )
    summary_tool.run()
    print(f"Final summary saved to: {final_summary_csv}")

if __name__ == "__main__":
    main()