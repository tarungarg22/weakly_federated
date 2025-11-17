# # shedular which will check if a PID "396547" is running or not
# # if not running then run "/home/tarun/weakly_federated/run_statistical_prototype_experiments.sh"
# #!/bin/b
# # It is py file so write python code
# import os
# import psutil
# import subprocess   
# import time
# from datetime import datetime

# PID_TO_CHECK = "396547"  # Replace with the actual PID you want to monitor
# SCRIPT_TO_RUN_1 = "/home/tarun/weakly_federated/run_statistical_prototype_experiments.sh"  # Replace with the actual script you want to run
# SCRIPT_TO_RUN_2 = "/home/tarun/weakly_federated/run_multiclass_statistical_prototype_experiments.sh"  # Replace with the actual script you want to run
# LOG_DIR = "/home/tarun/weakly_federated/nohups/exp_4"  # Directory for log files
# CHECK_INTERVAL = 600  # Check every 60 seconds
# def is_process_running(pid):
#     try:
#         process = psutil.Process(int(pid))
#         return process.is_running()
#     except (ValueError, psutil.NoSuchProcess):
#         return False

# def run_script_with_nohup(script_path, log_file):
#     """Run a bash script using nohup and redirect output to a log file"""
#     # Ensure log directory exists
#     os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
#     # Run script with nohup, redirecting both stdout and stderr to log file
#     command = f"nohup bash {script_path} > {log_file} 2>&1 &"
#     subprocess.Popen(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
#     print(f"Started {script_path} with output redirected to {log_file}")

# # if the process is not running for atleast 10 minutes  then run the script
# def main():
#     scripts_launched = False  # Flag to prevent re-launching
    
#     while True:
#         if not is_process_running(PID_TO_CHECK):
#             if not scripts_launched:  # Only launch once
#                 print(f"Process with PID {PID_TO_CHECK} is not running. Waiting 10 minutes before launching scripts...")
#                 # time.sleep(600)  # Wait for 10 minutes before checking again
                
#                 if not is_process_running(PID_TO_CHECK):
#                     print(f"Process with PID {PID_TO_CHECK} is still not running. Running the scripts now.")
                    
#                     # Generate timestamp for log files
#                     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#                     log_file_1 = f"{LOG_DIR}/cnet_binary_{timestamp}.log"
#                     log_file_2 = f"{LOG_DIR}/cnet_multi_{timestamp}.log"
                    
#                     # Run both scripts with nohup
#                     run_script_with_nohup(SCRIPT_TO_RUN_1, log_file_1)
#                     run_script_with_nohup(SCRIPT_TO_RUN_2, log_file_2)
                    
#                     scripts_launched = True
#                     print("Scripts launched. Scheduler will exit in 60 seconds...")
#                     time.sleep(60)
#                     print("Exiting scheduler.")
#                     break
#                 else:
#                     print(f"Process with PID {PID_TO_CHECK} started running again.")
#         else:
#             print(f"Process with PID {PID_TO_CHECK} is still running.")
#         time.sleep(CHECK_INTERVAL)
# if __name__ == "__main__":
#     main()

# shedular will kill a pid after 4 hrs and will run the bash script write a code
import os
import subprocess
import time
from datetime import datetime
PID_TO_KILL_1 = "1084136"  
PID_TO_KILL_2 = "1090774"
SCRIPT_TO_RUN_1 = "/home/tarun/weakly_federated/run_agg_net_statistical_prototype_experiments.sh"  # Replace with the actual script you want to run
SCRIPT_TO_RUN_2 = "/home/tarun/weakly_federated/run_agg_net_statistical_prototype_experiments_1.sh"  # Replace with the actual script you want to run
LOG_DIR = "/home/tarun/weakly_federated/nohups/exp_4"  # Directory for log files
KILL_INTERVAL = 14400  # Kill after 4 hours (14400 seconds)
def kill_process(pid):
    try:
        os.kill(int(pid), 9)  # Send SIGKILL
        print(f"Killed process with PID {pid}")
    except OSError as e:
        print(f"Error killing process with PID {pid}: {e}")
def run_script_with_nohup(script_path, log_file):
    """Run a bash script using nohup and redirect output to a log file"""
    # Ensure log directory exists
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Run script with nohup, redirecting both stdout and stderr to log file
    command = f"nohup bash {script_path} > {log_file} 2>&1 &"
    subprocess.Popen(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Started {script_path} with output redirected to {log_file}")
def main():
    while True:
        print(f"Waiting for {KILL_INTERVAL} seconds before killing PID {PID_TO_KILL}...")
        time.sleep(KILL_INTERVAL)
        
        # Kill the process
        kill_process(PID_TO_KILL_1)
        kill_process(PID_TO_KILL_2)
        
        # Generate timestamp for log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file_1 = f"{LOG_DIR}/agg_net_{timestamp}.log"
        log_file_2 = f"{LOG_DIR}/agg_net_1_{timestamp}.log"
        
        # Run the script with nohup
        run_script_with_nohup(SCRIPT_TO_RUN_1, log_file_1)
        run_script_with_nohup(SCRIPT_TO_RUN_2, log_file_2)
if __name__ == "__main__":
    main()