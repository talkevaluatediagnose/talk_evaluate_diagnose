#!/bin/bash

python tools/download_dataset.py
python tools/summary_tool_main.py --logs_folder sanitized_logs_v1/tau2bench/gpt-4o-mini/nonexpert --verbose