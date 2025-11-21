#!/bin/bash

python download_dataset.py
python run.py sanitized_logs_v1/tau2bench easy
python run.py sanitized_logs_v1/tau2bench
python run.py sanitized_logs_v1/toolsandbox