#!/bin/bash

python download_agent_improvement_dataset.py
python run.py agent_improvement_logs/tau2bench/human_notes special
python run.py agent_improvement_logs/tau2bench/error_insert special
python run.py agent_improvement_logs/toolsandbox/human_notes
python run.py agent_improvement_logs/toolsandbox/error_insert