import os
import subprocess
import pandas as pd

# --- Config ---
FULLDATA = "fulldata.csv"
MAINDATA = "maindata.csv"
NAMES = "names.csv"
TIME = "time.csv"

DATAANALYSIS_DIR = "dataAnalysis"
STATDATA = os.path.join(DATAANALYSIS_DIR, "statdata.csv")

SCRIPTS = [
    "metric.py",            # creates input.txt
    "cabal run",            #  Haskell backend, creates output.txt
    "outputToMatches.py",   # creates matches.csv
    "matchless.py"          # creates matchless.txt
]

os.makedirs(DATAANALYSIS_DIR, exist_ok=True)


# --- Helpers ---
def run_script(command):
    """Run a Python script or shell command safely."""
    try:
        print(f"\n▶ Running: {command}")
        if command == "cabal run":
            subprocess.run(command, shell=True, check=True)
        else:
            subprocess.run(["python", command], check=True)
        print(f"Finished: {command}")
    except subprocess.CalledProcessError as e:
        print(f"Error running {command}: {e}")
        exit(1)


# --- Pipeline Steps ---
def preprocess():
    print(f"\nLoading {FULLDATA}")
    df = pd.read_csv(FULLDATA)

    # Save time column
    df.iloc[:, [0]].to_csv(TIME, index=False)
    print(f"Saved {TIME}")

    # Create maindata.csv
    main_df = df.drop(df.columns[[0, 1, -1]], axis=1)
    main_df.to_csv(MAINDATA, index=False)
    print(f"Saved {MAINDATA}")

    # Save names.csv (first column of maindata)
    main_df.iloc[:, 0].to_csv(NAMES, index=False, header=False)
    print(f"Saved {NAMES}")

    # Create statdata.csv
    stat_df = main_df.drop(main_df.columns[[0, 1, 2, 3]], axis=1)
    stat_df.to_csv(STATDATA, index=False)
    print(f"Saved {STATDATA}")


def run_pipeline():
    for script in SCRIPTS:
        run_script(script)


# --- Main ---
if __name__ == "__main__":
    preprocess()
    run_pipeline()

    print("""
All scripts completed!

Next steps:
- To send matches → run mail.py
- Data analysis → check dataAnalysis/
- PCA → pca.py or interactive-pca.py
- K-means → means.py
""")