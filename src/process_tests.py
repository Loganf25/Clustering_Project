import subprocess
import re
import csv
import os
import math

# --- Configuration ---
DATASET_DIR = "phase5_data_sets" # Make sure this directory exists relative to the script
DATASETS = [
    "ecoli.txt", "ionosphere.txt", "iris_bezdek.txt", "landsat.txt",
    "letter_recognition.txt", "mfeat-fou.txt", "optdigits.txt", "ruspini.txt", "wine.txt", "yeast.txt"
]
JAVA_CLASS_NAME = "test"
MAX_ITERATIONS = 100
CONVERGENCE_THRESH = 0.000001
NUM_RUNS_PER_DATASET = 8 # Renamed for clarity - Java program runs this many times
# K_MIN, K_MAX removed as K is now determined from the file
OUTPUT_CSV_FILE = "kmeans_best_external_results.csv" # Changed output file name
# --- End Configuration ---

def get_true_k(dataset_path):
    """Reads the dataset file header to find the number of true clusters."""
    try:
        with open(dataset_path, 'r') as f:
            first_line = f.readline()
            parts = first_line.split()
            if len(parts) >= 3:
                # Assuming format: num_points features num_true_clusters
                return int(parts[2])
            else:
                print(f"  Warning: Could not parse header line in {os.path.basename(dataset_path)}: '{first_line.strip()}'")
                return None
    except FileNotFoundError:
        print(f"  Error: Dataset file not found at {dataset_path} while trying to read K.")
        return None
    except ValueError:
        print(f"  Warning: Could not convert true cluster count to int in {os.path.basename(dataset_path)} from header: '{first_line.strip()}'")
        return None
    except Exception as e:
        print(f"  Error reading true K from {os.path.basename(dataset_path)}: {e}")
        return None


def parse_java_output_for_best_external(output_text, expected_runs):
    """
    Parses the combined standard output of the Java program for multiple runs.
    Finds the run with the HIGHEST Rand Index (RI) and the run with the
    HIGHEST Jaccard Index (JI). Returns metrics for both.
    """
    # Metrics for the run with the best RI
    best_ri = -float('inf')
    sse_at_best_ri = None
    ji_at_best_ri = None
    run_num_best_ri = -1

    # Metrics for the run with the best JI
    best_ji = -float('inf')
    sse_at_best_ji = None
    ri_at_best_ji = None
    run_num_best_ji = -1

    runs_found = 0

    # Regex patterns
    sse_pattern = re.compile(r"Iteration\s+\d+:\s+SSE\s*=\s*([0-9.eE+-]+)")
    ri_pattern = re.compile(r"Rand Index:\s*([0-9.eE+-]+)")
    ji_pattern = re.compile(r"Jaccard Index:\s*([0-9.eE+-]+)")

    # Split the output into blocks for each run
    run_blocks = re.split(r"(?=Run\s+\d+)", output_text)
    run_blocks = [block for block in run_blocks if block.strip() and block.strip().startswith("Run")]

    if len(run_blocks) < expected_runs:
        print(f"  Warning: Expected {expected_runs} runs in output, found {len(run_blocks)}. Parsing may be incomplete.")

    for i, block in enumerate(run_blocks):
        if i >= expected_runs:
            break

        runs_found += 1
        run_number = i + 1 # Track the actual run number
        current_final_sse = None
        current_ri = None
        current_ji = None

        # Parse SSE (last one in the block)
        sse_matches = sse_pattern.findall(block)
        if sse_matches:
            try:
                current_final_sse = float(sse_matches[-1])
            except ValueError:
                print(f"  Warning: Could not parse final SSE for run {run_number}.")
                # Continue processing RI/JI even if SSE fails for this run

        # Parse Rand Index
        ri_match = ri_pattern.search(block)
        if ri_match:
            try:
                current_ri = float(ri_match.group(1))
            except ValueError:
                 print(f"  Warning: Could not parse Rand Index for run {run_number}.")

        # Parse Jaccard Index
        ji_match = ji_pattern.search(block)
        if ji_match:
            try:
                current_ji = float(ji_match.group(1))
            except ValueError:
                 print(f"  Warning: Could not parse Jaccard Index for run {run_number}.")

        # --- Check for Best RI ---
        if current_ri is not None and current_ri > best_ri:
            best_ri = current_ri
            sse_at_best_ri = current_final_sse # Store SSE from this run
            ji_at_best_ri = current_ji       # Store JI from this run
            run_num_best_ri = run_number

        # --- Check for Best JI ---
        if current_ji is not None and current_ji > best_ji:
            best_ji = current_ji
            sse_at_best_ji = current_final_sse # Store SSE from this run
            ri_at_best_ji = current_ri       # Store RI from this run
            run_num_best_ji = run_number

    if runs_found == 0:
         print("  Error: No runs detected in output.")
         return None

    if best_ri == -float('inf') and best_ji == -float('inf'):
        print("  Error: Could not determine best RI or best JI from runs.")
        return None # Indicate failure

    # Prepare results, handling cases where parsing might have failed for associated metrics
    results = {
        "best_ri": best_ri if best_ri > -float('inf') else 'N/A',
        "sse_at_best_ri": sse_at_best_ri if sse_at_best_ri is not None else 'N/A',
        "ji_at_best_ri": ji_at_best_ri if ji_at_best_ri is not None else 'N/A',
        "run_num_best_ri": run_num_best_ri if run_num_best_ri != -1 else 'N/A',

        "best_ji": best_ji if best_ji > -float('inf') else 'N/A',
        "sse_at_best_ji": sse_at_best_ji if sse_at_best_ji is not None else 'N/A',
        "ri_at_best_ji": ri_at_best_ji if ri_at_best_ji is not None else 'N/A',
        "run_num_best_ji": run_num_best_ji if run_num_best_ji != -1 else 'N/A',
    }
    return results

# --- Main Execution Logic ---
results_data = []

if not os.path.isdir(DATASET_DIR):
    print(f"Error: Dataset directory '{DATASET_DIR}' not found.")
    exit()

for dataset_file in DATASETS:
    dataset_path = os.path.join(DATASET_DIR, dataset_file)
    if not os.path.exists(dataset_path):
        print(f"Dataset file not found: {dataset_path}. Skipping.")
        continue

    print(f"Processing dataset: {dataset_file}")

    # --- Get the true K for this dataset ---
    true_k = get_true_k(dataset_path)
    if true_k is None:
        print(f"  Skipping dataset {dataset_file} due to missing or invalid true K value.")
        continue # Skip to the next dataset if K cannot be determined

    print(f"  Using True K={true_k}...")

    # --- Run Java program ONCE per dataset with the true K ---
    # The Java program internally performs NUM_RUNS_PER_DATASET runs

    java_command = [
        "java",
        JAVA_CLASS_NAME,
        dataset_path,
        str(true_k), # Use the true K value read from the file
        str(MAX_ITERATIONS),
        str(CONVERGENCE_THRESH),
        str(NUM_RUNS_PER_DATASET) # Java program handles the multiple runs
    ]

    try:
        # Execute the Java program, capture output
        process = subprocess.run(
            java_command,
            capture_output=True,
            text=True,
            check=True,
            encoding='utf-8'
        )

        # Parse the combined output to find best RI and best JI runs
        best_metrics = parse_java_output_for_best_external(process.stdout, NUM_RUNS_PER_DATASET)

        if best_metrics:
            print(f"    Best RI Run ({best_metrics['run_num_best_ri']}) -> RI: {best_metrics['best_ri']}, SSE: {best_metrics['sse_at_best_ri']}, JI: {best_metrics['ji_at_best_ri']}")
            print(f"    Best JI Run ({best_metrics['run_num_best_ji']}) -> JI: {best_metrics['best_ji']}, SSE: {best_metrics['sse_at_best_ji']}, RI: {best_metrics['ri_at_best_ji']}")

            # Format results for CSV, handling 'N/A'
            def format_metric(value, precision=8):
                if isinstance(value, str): # Handles 'N/A'
                    return value
                try: # Format numbers
                    return f"{float(value):.{precision}f}"
                except (ValueError, TypeError):
                    return 'N/A' # Fallback if conversion fails unexpectedly

            results_data.append([
                dataset_file,
                true_k,
                # Best RI run metrics
                format_metric(best_metrics['best_ri']),
                format_metric(best_metrics['sse_at_best_ri']),
                format_metric(best_metrics['ji_at_best_ri']),
                best_metrics['run_num_best_ri'],
                # Best JI run metrics
                format_metric(best_metrics['best_ji']),
                format_metric(best_metrics['sse_at_best_ji']),
                format_metric(best_metrics['ri_at_best_ji']),
                best_metrics['run_num_best_ji']
            ])
        else:
             print(f"    Could not determine best run metrics for True K={true_k}.")


    except subprocess.CalledProcessError as e:
        print(f"  Error running Java program for True K={true_k}:")
        print(f"    Command: {' '.join(e.cmd)}")
        print(f"    Return Code: {e.returncode}")
        if e.stderr:
             print(f"    Stderr: {e.stderr.strip()}")
        if e.stdout:
             print(f"    Stdout: {e.stdout.strip()}") # Might contain Java errors
    except FileNotFoundError:
        print(f"Error: 'java' command not found. Is Java installed and in your PATH?")
        exit()
    except Exception as e:
        print(f"  An unexpected error occurred for True K={true_k}: {e}")

# --- Write results to CSV ---
print(f"\nWriting results to {OUTPUT_CSV_FILE}...")
try:
    with open(OUTPUT_CSV_FILE, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Write updated header
        writer.writerow([
            "Dataset", "True_K",
            "Best_RI", "SSE_at_Best_RI", "JI_at_Best_RI", "RunNum_Best_RI",
            "Best_JI", "SSE_at_Best_JI", "RI_at_Best_JI", "RunNum_Best_JI"
            ])
        # Write data
        writer.writerows(results_data)
    print("Results successfully written.")
except IOError as e:
    print(f"Error writing CSV file: {e}")

print("\nAnalysis complete.")