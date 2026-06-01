import subprocess
import sys
import time
import torch
import os  # <-- FIX: Import the 'os' module

def start_simulation():
    """Starts the server and client processes for the simulation."""
    
    # 1. Start the FL Server in a new process
    print("Starting FL Server...")
    server_command = [sys.executable, "-u", "fl_server.py"]
    server_process = subprocess.Popen(server_command, stdout=sys.stdout, stderr=sys.stderr)
    
    # Give the server a moment to start up
    time.sleep(10)

    # 2. Start the FL Clients in new processes
    num_clients = 2
    client_processes = []
    
    # Detect the number of available GPUs
    num_gpus = torch.cuda.device_count()
    print(f"Detected {num_gpus} GPUs.")

    for i in range(num_clients):
        print(f"Starting FL Client {i}...")
        
        # Assign a GPU to the client process
        gpu_id = i % num_gpus if num_gpus > 0 else -1
        client_env = os.environ.copy()
        
        if gpu_id != -1:
            client_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"  -> Assigning Client {i} to GPU {gpu_id}")
        
        client_command = [sys.executable, "-u", "fl_client.py"]
        # Pass the client ID as a command-line argument
        client_command.extend(["--client-id", str(i)])

        client_processes.append(
            subprocess.Popen(client_command, stdout=sys.stdout, stderr=sys.stderr, env=client_env)
        )

    # 3. Wait for all processes to complete
    print("\nSimulation is running. Waiting for server and clients to finish...")
    server_process.wait()
    for p in client_processes:
        p.wait()

    print("Federated Learning simulation has completed.")

if __name__ == "__main__":
    start_simulation()

